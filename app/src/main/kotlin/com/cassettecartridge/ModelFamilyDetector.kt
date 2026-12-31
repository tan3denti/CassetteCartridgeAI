package com.cassettecartridge

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.InflaterInputStream

/**
 * .litertlm の中身からモデル系列（Gemma / Qwen3 / Llama など）を判定する。
 *
 * ファイル全体（数GB）を走査せず、ヘッダのFlatBufferを読んで
 * メタデータとトークナイザのセクションだけを見る。判定はモデル変更時に
 * 一度だけ行い、結果は呼び出し側が保存して使い回す想定。
 *
 * ヘッダ形式（LiteRT-LM litertlm_header_schema.fbs）:
 *   bytes 0..7   "LITERTLM"
 *   bytes 24..31 ヘッダ末尾オフセット（uint64 LE）
 *   bytes 32..   LiteRTLMMetaData FlatBuffer
 *     field 1: section_metadata -> field 0: objects[]
 *       SectionObject: field 1 begin_offset, field 2 end_offset, field 3 data_type
 *     data_type: 4=SP_Tokenizer, 5=LlmMetadataProto, 6=HF_Tokenizer_Zlib
 */
object ModelFamilyDetector {

    private data class Signature(val label: String, val patterns: List<String>, val weight: Int)

    // 特殊トークンは系列ごとにほぼ一意なので重みを大きくする。
    // 系列名そのものの文字列はメタデータに残っていることがあるが、
    // 別系列の語彙に紛れる可能性もあるため重みは小さくする。
    private val signatures = listOf(
        Signature("Gemma", listOf("<start_of_turn>", "<end_of_turn>"), 10),
        Signature("Qwen3", listOf("qwen3"), 6),
        Signature("Qwen", listOf("<|im_start|>", "<|im_end|>"), 10),
        Signature("Llama", listOf("<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>"), 10),
        Signature("DeepSeek", listOf("begin\u2581of\u2581sentence", "<\uFF5Cend\u2581of\u2581sentence\uFF5C>"), 10),
        Signature("Mistral", listOf("[INST]", "[/INST]"), 8),
        Signature("Phi", listOf("<|endoftext|>", "<|user|>", "<|assistant|>"), 4),
        Signature("Gemma", listOf("gemma"), 3),
        Signature("Qwen", listOf("qwen"), 3),
        Signature("Llama", listOf("llama"), 3),
        Signature("DeepSeek", listOf("deepseek"), 3),
        Signature("Mistral", listOf("mistral"), 3),
    )

    private const val MAX_HEADER_BYTES = 64L * 1024 * 1024
    private const val MAX_SECTION_SCAN_BYTES = 64L * 1024 * 1024
    private const val CHUNK = 256 * 1024

    /**
     * 系列名を返す。判定できなければ null。
     * [fileNameHint] は選択時の元ファイル名（あれば）。中身の判定が
     * 付かない場合の補助にだけ使う。
     */
    fun detect(file: File, fileNameHint: String? = null): String? {
        val scores = mutableMapOf<String, Int>()
        // パターンごとに1回だけ数える。チャンクごとに加算すると、語彙に
        // 何度も出てくる系列名の文字列が特殊トークンの重みを上回ってしまう。
        val counted = mutableSetOf<String>()
        try {
            RandomAccessFile(file, "r").use { raf ->
                for ((begin, end, dataType) in readSections(raf)) {
                    when (dataType) {
                        4, 5 -> scanRange(raf, begin, end, scores, counted) // SP_Tokenizer / LlmMetadataProto
                        6 -> scanZlibSection(raf, begin, end, scores, counted) // HF_Tokenizer_Zlib
                    }
                }
            }
        } catch (e: Exception) {
            // 壊れたヘッダ等では判定を諦め、ファイル名ヒントに落とす。
        }
        val best = scores.maxByOrNull { it.value }
        if (best != null && best.value > 0) return best.key
        return labelFromFileName(fileNameHint)
    }

    private fun labelFromFileName(name: String?): String? {
        val lower = name?.lowercase() ?: return null
        return when {
            "qwen3" in lower -> "Qwen3"
            "qwen" in lower -> "Qwen"
            "gemma" in lower -> "Gemma"
            "llama" in lower -> "Llama"
            "deepseek" in lower -> "DeepSeek"
            "mistral" in lower -> "Mistral"
            "phi-" in lower || "phi_" in lower -> "Phi"
            else -> null
        }
    }

    private data class Section(val begin: Long, val end: Long, val dataType: Int)

    private fun readSections(raf: RandomAccessFile): List<Section> {
        if (raf.length() < 32) return emptyList()
        val preamble = ByteArray(32)
        raf.seek(0)
        raf.readFully(preamble)
        if (!preamble.copyOfRange(0, 8).contentEquals("LITERTLM".toByteArray(Charsets.US_ASCII))) {
            return emptyList()
        }
        val headerEnd = ByteBuffer.wrap(preamble, 24, 8).order(ByteOrder.LITTLE_ENDIAN).long
        if (headerEnd <= 32 || headerEnd > raf.length() || headerEnd - 32 > MAX_HEADER_BYTES) {
            return emptyList()
        }
        val header = ByteArray((headerEnd - 32).toInt())
        raf.seek(32)
        raf.readFully(header)
        val buf = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)

        fun u16(at: Int) = buf.getShort(at).toInt() and 0xFFFF
        fun i32(at: Int) = buf.getInt(at)
        fun ref(at: Int) = at + i32(at)
        // テーブルの field 番目の位置。無ければ -1。
        fun field(table: Int, index: Int): Int {
            val vtable = table - i32(table)
            val entry = 4 + 2 * index
            if (entry >= u16(vtable)) return -1
            val offset = u16(vtable + entry)
            return if (offset == 0) -1 else table + offset
        }
        fun tableField(table: Int, index: Int): Int {
            val at = field(table, index)
            return if (at < 0) -1 else ref(at)
        }
        fun vectorTables(table: Int, index: Int): List<Int> {
            val at = field(table, index)
            if (at < 0) return emptyList()
            val vector = ref(at)
            val count = i32(vector)
            if (count < 0 || count > 4096) return emptyList()
            return (0 until count).map { ref(vector + 4 + 4 * it) }
        }

        val root = i32(0)
        val sectionMetadata = tableField(root, 1)
        if (sectionMetadata < 0) return emptyList()
        return vectorTables(sectionMetadata, 0).mapNotNull { obj ->
            val beginAt = field(obj, 1)
            val endAt = field(obj, 2)
            val typeAt = field(obj, 3)
            if (beginAt < 0 || endAt < 0 || typeAt < 0) return@mapNotNull null
            val begin = buf.getLong(beginAt)
            val end = buf.getLong(endAt)
            val dataType = buf.get(typeAt).toInt() and 0xFF
            if (begin < 0 || end <= begin || end > raf.length()) null
            else Section(begin, end, dataType)
        }
    }

    private fun scanRange(raf: RandomAccessFile, begin: Long, end: Long, scores: MutableMap<String, Int>, counted: MutableSet<String>) {
        val limit = minOf(end, begin + MAX_SECTION_SCAN_BYTES)
        raf.seek(begin)
        var remaining = limit - begin
        var carry = ByteArray(0)
        val buffer = ByteArray(CHUNK)
        while (remaining > 0) {
            val read = raf.read(buffer, 0, minOf(CHUNK.toLong(), remaining).toInt())
            if (read <= 0) break
            remaining -= read
            carry = scoreChunk(carry, buffer, read, scores, counted)
        }
    }

    private fun scanZlibSection(raf: RandomAccessFile, begin: Long, end: Long, scores: MutableMap<String, Int>, counted: MutableSet<String>) {
        // 先頭8バイトは展開後サイズ。その後がzlibストリーム。
        if (end - begin <= 8) return
        raf.seek(begin + 8)
        val raw = object : java.io.InputStream() {
            private var remaining = end - begin - 8
            override fun read(): Int {
                if (remaining <= 0) return -1
                val value = raf.read()
                if (value >= 0) remaining--
                return value
            }
            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (remaining <= 0) return -1
                val read = raf.read(b, off, minOf(len.toLong(), remaining).toInt())
                if (read > 0) remaining -= read
                return read
            }
        }
        InflaterInputStream(raw).use { inflater ->
            var scanned = 0L
            var carry = ByteArray(0)
            val buffer = ByteArray(CHUNK)
            while (scanned < MAX_SECTION_SCAN_BYTES) {
                val read = inflater.read(buffer)
                if (read <= 0) break
                scanned += read
                carry = scoreChunk(carry, buffer, read, scores, counted)
            }
        }
    }

    /** チャンク境界でパターンが切れないよう末尾を次へ持ち越す。 */
    private fun scoreChunk(
        carry: ByteArray,
        buffer: ByteArray,
        length: Int,
        scores: MutableMap<String, Int>,
        counted: MutableSet<String>
    ): ByteArray {
        val joined = carry + buffer.copyOf(length)
        // ASCIIだけ小文字化して系列名の大小文字の揺れを吸収する。
        // 特殊トークンは元々小文字なので影響しない。UTF-8の多バイト
        // 文字（DeepSeekの特殊トークン等）はバイト列のまま比べる。
        val lowered = ByteArray(joined.size) { i ->
            val b = joined[i].toInt()
            if (b in 65..90) (b + 32).toByte() else joined[i]
        }
        for (signature in signatures) {
            for (pattern in signature.patterns) {
                val needle = pattern.lowercase().toByteArray(Charsets.UTF_8)
                if (pattern !in counted && indexOf(lowered, needle) >= 0) {
                    counted += pattern
                    scores[signature.label] = (scores[signature.label] ?: 0) + signature.weight
                }
            }
        }
        val keep = minOf(joined.size, 64)
        return joined.copyOfRange(joined.size - keep, joined.size)
    }

    private fun indexOf(haystack: ByteArray, needle: ByteArray): Int {
        if (needle.isEmpty() || needle.size > haystack.size) return -1
        outer@ for (i in 0..haystack.size - needle.size) {
            for (j in needle.indices) {
                if (haystack[i + j] != needle[j]) continue@outer
            }
            return i
        }
        return -1
    }
}
