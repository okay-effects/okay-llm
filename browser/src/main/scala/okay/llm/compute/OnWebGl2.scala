package okay.llm.compute

import scala.concurrent.Future
import scala.scalajs.js
import scala.scalajs.js.Dynamic.global as g
import scala.scalajs.js.typedarray.*

/**
 * THE DEVICE ON WEBGL2, where WebGPU is missing (Safari before 26, old phones): a tensor is a float texture of
 * four values a texel, its texels in a line 2048 wide (texel i at (i mod 2048, i div 2048)), a weight's words an
 * unsigned-integer texture the same way, its scales and biases float ones; an op a fragment shader drawn into the
 * output's texture (`Glsl`), a texel four outputs. Reads back at once (readPixels). Needs EXT_color_buffer_float.
 */
final class OnWebGl2 private (gl: js.Dynamic, val adapter: String, pooled: Long, headsAtOnce: Int,
    maximum: Long, compactCache: Boolean) extends Compute:
  val api = "WebGL2"
  override def close(): Unit =
    val ext = gl.getExtension("WEBGL_lose_context")
    if ext != null then ext.loseContext()
    bytes = 0L
  /** THE CONTEXT LOST: a phone's browser takes the GPU's memory back from a page silently (iOS at a few hundred MB);
   * every op after it fails in some other way (a shader that is not a shader) — so it is asked for, and said */
  private def check(): Unit =
    if gl.isContextLost().asInstanceOf[Boolean] then
      throw IllegalStateException(f"WebGL2 lost its context with ${bytes / 1048576}%d MB in textures: this browser gives a page less GPU memory than the model needs")
  final class T(val rows: Int, val cols: Int, val tex: js.Dynamic, val h: Int, val half: Boolean = false)
  final class W(val out: Int, val in: Int, val words: js.Dynamic, val scales: js.Dynamic, val biases: js.Dynamic)
  private val WIDTH = 2048
  private val TEX = 0x0DE1; private val RGBA32F = 0x8814; private val RGBA = 0x1908; private val FLOAT = 0x1406
  private val RGBA32UI = 0x8D70; private val RGBA_INTEGER = 0x8D99; private val UINT = 0x1405
  private val NEAREST = 0x2600; private val FB = 0x8D40; private val COLOR0 = 0x8CE0
  /** the bytes held in textures now */
  var bytes = 0L
  var peakBytes = 0L

  private def height(texels: Int) = math.max(1, (texels + WIDTH - 1) / WIDTH)
  private val RGBA16F = 0x881A; private val HALF = 0x140B
  /** a texture of `h` rows: floats (RGBA32F), words (RGBA32UI), or halves (RGBA16F: a weight's scales and biases,
   * BF16 in the file — half the memory of floats, sampled as floats) */
  private def texture(h: Int, data: js.Any, kind: Int): js.Dynamic =
    val needed = WIDTH.toLong * h * (if kind == 2 then 8L else 16L)
    if bytes + needed > maximum then trimPool()
    require(bytes + needed <= maximum,
      s"WebGL2 memory budget reached (${maximum / 1048576} MiB); the model was stopped before another allocation")
    val t = gl.createTexture()
    gl.bindTexture(TEX, t)
    kind match
      case 0 => gl.texImage2D(TEX, 0, RGBA32F, WIDTH, h, 0, RGBA, FLOAT, data)
      case 1 => gl.texImage2D(TEX, 0, RGBA32UI, WIDTH, h, 0, RGBA_INTEGER, UINT, data)
      case _ => gl.texImage2D(TEX, 0, RGBA16F, WIDTH, h, 0, RGBA, HALF, data)
    val error = gl.getError().asInstanceOf[Int]
    if error != 0 then
      gl.deleteTexture(t)
      throw IllegalStateException(s"WebGL2 texture allocation failed (error $error)")
    gl.texParameteri(TEX, 0x2801, NEAREST); gl.texParameteri(TEX, 0x2800, NEAREST)
    gl.texParameteri(TEX, 0x2802, 0x812F); gl.texParameteri(TEX, 0x2803, 0x812F)
    bytes += needed
    peakBytes = math.max(peakBytes, bytes)
    check()
    t
  private def floatTexture(data: Array[Float]): (js.Dynamic, Int) =
    val h = height((data.length + 3) / 4)
    val padded = new Float32Array(WIDTH * h * 4); padded.set(data.toTypedArray)
    (texture(h, padded, 0), h)
  private def wordTexture(data: Array[Int]): js.Dynamic =
    val h = height((data.length + 3) / 4)
    val padded = new Uint32Array(WIDTH * h * 4); padded.set(new Uint32Array(data.toTypedArray.buffer))
    texture(h, padded, 1)
  def tensor(rows: Int, cols: Int, data: Array[Float]): T =
    require(cols % 4 == 0, s"cols $cols not a multiple of 4")
    val (t, h) = floatTexture(data); T(rows, cols, t, h)
  private def halfTexture(data: Array[Float]): js.Dynamic =
    val h = height((data.length + 3) / 4)
    val padded = new Uint16Array(WIDTH * h * 4)
    var i = 0
    while i < data.length do { padded(i) = OnWebGl2.half(data(i)); i += 1 }
    texture(h, padded, 2)
  def quantized(q: QLinear): W = W(q.out, q.in, wordTexture(q.words), halfTexture(q.scales), halfTexture(q.biases))
  /** A WEIGHT STRAIGHT FROM THE FILE'S BYTES: the words sent from a view of the fetched buffer (the full rows as they
   * lie, the last row padded alone), the BF16 scales and biases made halves in one pass — where `quantized` from a
   * `QLinear` made three copies of every weight on its way (a Scala array, a typed one, a padded one): 400 MB of a
   * phone's tab while the model loaded (okay-desk specs/phone.md §4.1) */
  def quantizedFrom(out: Int, in: Int, words: Uint32Array, scales: Uint16Array, biases: Uint16Array): W =
    W(out, in, wordView(words), bf16Texture(scales), bf16Texture(biases))
  private def wordView(words: Uint32Array): js.Dynamic =
    val n = words.length
    val h = height((n + 3) / 4)
    val t = texture(h, null, 1)
    val full = n / (WIDTH * 4)
    if full > 0 then
      gl.texSubImage2D(TEX, 0, 0, 0, WIDTH, full, RGBA_INTEGER, UINT, words.subarray(0, full * WIDTH * 4))
    if n > full * WIDTH * 4 then
      val last = new Uint32Array(WIDTH * 4); last.set(words.subarray(full * WIDTH * 4))
      gl.texSubImage2D(TEX, 0, 0, full, WIDTH, 1, RGBA_INTEGER, UINT, last)
    t
  private def bf16Texture(raw: Uint16Array): js.Dynamic =
    val h = height((raw.length + 3) / 4)
    val padded = new Uint16Array(WIDTH * h * 4)
    var i = 0
    while i < raw.length do
      padded(i) = OnWebGl2.half(java.lang.Float.intBitsToFloat(raw(i) << 16)); i += 1
    texture(h, padded, 2)
  // A POOL OF TEXTURES by height: an op takes one of its size, a release puts it back — a texture created and
  // deleted for every op (thousands a question) was freed late by a phone's driver and the tab died; the pool holds
  // at most `pooled` bytes, the rest deleted
  private val pool = scala.collection.mutable.Map.empty[Int, List[js.Dynamic]]
  private val halfPool = scala.collection.mutable.Map.empty[Int, List[js.Dynamic]]
  private var pooledBytes = 0L
  private def trimPool(): Unit =
    pool.foreach { (h, textures) =>
      textures.foreach(gl.deleteTexture(_))
      bytes -= WIDTH.toLong * h * 16L * textures.size
    }
    pool.clear()
    halfPool.foreach { (h, textures) =>
      textures.foreach(gl.deleteTexture(_))
      bytes -= WIDTH.toLong * h * 8L * textures.size
    }
    halfPool.clear()
    pooledBytes = 0L
  // A HEIGHT IN STEPS (1, 2, 3, 4, 6, 8, 12, …): the pool is by height, and a task of another length asks for other
  // heights — the textures of the last task lay in the pool unused while every op of the new one made and deleted
  // its own (some 180 a reading on a phone, freed late, the tab died on the second task). In steps, tasks of near
  // lengths share textures; a texture is at most a third taller than needed (the shaders stop at `total`)
  private def step(h: Int): Int =
    var p = 1
    while p * 2 < h do p *= 2
    val s = if h <= p then p else if h <= p + p / 2 then p + p / 2 else p * 2
    math.min(s, 4096)
  private def empty(rows: Int, cols: Int): T =
    val h = step(height(rows * cols / 4))
    pool.getOrElse(h, Nil) match
      case t :: rest => pool(h) = rest; pooledBytes -= WIDTH * h * 16L; T(rows, cols, t, h)
      case Nil => T(rows, cols, texture(h, null, 0), h)
  /** the textures of other heights let go first when the pool is full: the pool follows the work of now, not the
   * work of a task before */
  private def evict(h: Int, half: Boolean, size: Long): Unit =
    for (target, unit) <- Seq(pool -> 16L, halfPool -> 8L); other <- target.keys.toVector
      if pooledBytes + size > pooled && (other != h || (target eq pool) == half) do
      val textures = target(other)
      target -= other
      textures.foreach(gl.deleteTexture(_))
      val freed = WIDTH.toLong * other * unit * textures.size
      bytes -= freed; pooledBytes -= freed
  def release(x: T): Unit =
    val size = WIDTH.toLong * x.h * (if x.half then 8L else 16L)
    if pooledBytes + size > pooled && size <= pooled then evict(x.h, x.half, size)
    if pooledBytes + size <= pooled then
      val target = if x.half then halfPool else pool
      target(x.h) = x.tex :: target.getOrElse(x.h, Nil)
      pooledBytes += size
    else { gl.deleteTexture(x.tex); bytes -= size }
  override def cache(x: T): T =
    if !compactCache || x.half then x
    else
      val h = step(height(x.rows * x.cols / 4))
      val out = halfPool.getOrElse(h, Nil) match
        case t :: rest =>
          halfPool(h) = rest
          pooledBytes -= WIDTH.toLong * h * 8L
          T(x.rows, x.cols, t, h, true)
        case Nil => T(x.rows, x.cols, texture(h, null, 2), h, true)
      draw(sliceP, out, Seq("off" -> 0), Nil, Seq("X" -> x.tex))
      release(x)
      out

  private def program(code: String): js.Dynamic =
    def shader(kind: Int, src: String) =
      val s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s)
      if !gl.getShaderParameter(s, 0x8B81).asInstanceOf[Boolean] then
        throw IllegalStateException("a shader: " + gl.getShaderInfoLog(s))
      s
    val p = gl.createProgram()
    gl.attachShader(p, shader(0x8B31, Glsl.vertex)); gl.attachShader(p, shader(0x8B30, code)); gl.linkProgram(p)
    if !gl.getProgramParameter(p, 0x8B82).asInstanceOf[Boolean] then
      throw IllegalStateException("a program: " + gl.getProgramInfoLog(p))
    p
  private lazy val linearP = program(Glsl.linearShared); private lazy val normP = program(Glsl.rmsNorm)
  private lazy val ropeP = program(Glsl.headNormRope); private lazy val scoresP = program(Glsl.scores)
  private lazy val attendP = program(Glsl.attend); private lazy val addP = program(Glsl.add)
  private lazy val swigluP = program(Glsl.swiglu); private lazy val sliceP = program(Glsl.slice)
  private lazy val concatP = program(Glsl.concat); private lazy val logProbP = program(Glsl.logProb)
  private lazy val ropeSegP = program(Glsl.headNormRopeSegments); private lazy val scoresSegP = program(Glsl.scoresSegments)
  private lazy val attendSegP = program(Glsl.attendSegments)
  private val vao = gl.createVertexArray()
  private val fb = gl.createFramebuffer()

  /** one draw into `out`: the program, its int and float uniforms, its textures by name */
  private def draw(p: js.Dynamic, out: T, ints: Seq[(String, Int)], floats: Seq[(String, Float)],
      textures: Seq[(String, js.Dynamic)]): T =
    check()
    gl.bindFramebuffer(FB, fb)
    gl.framebufferTexture2D(FB, COLOR0, TEX, out.tex, 0)
    gl.viewport(0, 0, WIDTH, out.h)
    gl.useProgram(p)
    gl.uniform1i(gl.getUniformLocation(p, "total"), out.rows * out.cols / 4)
    for (name, v) <- ints do gl.uniform1i(gl.getUniformLocation(p, name), v)
    for (name, v) <- floats do gl.uniform1f(gl.getUniformLocation(p, name), v)
    for ((name, tex), unit) <- textures.zipWithIndex do
      gl.activeTexture(0x84C0 + unit); gl.bindTexture(TEX, tex)
      gl.uniform1i(gl.getUniformLocation(p, name), unit)
    gl.bindVertexArray(vao)
    gl.drawArrays(0x0004, 0, 3)
    for unit <- textures.indices do { gl.activeTexture(0x84C0 + unit); gl.bindTexture(TEX, null) }
    out

  def linear(x: T, w: W): T =
    draw(linearP, empty(x.rows, w.out), Seq("rows" -> x.rows, "inn" -> w.in, "outn" -> w.out), Nil,
      Seq("X" -> x.tex, "Wd" -> w.words, "S" -> w.scales, "B" -> w.biases))
  def rmsNorm(x: T, w: T, eps: Float): T =
    draw(normP, empty(x.rows, x.cols), Seq("cols" -> x.cols), Seq("eps" -> eps), Seq("X" -> x.tex, "Wn" -> w.tex))
  def headNormRope(x: T, w: T, heads: Int, headDim: Int, eps: Float, theta: Float, pos0: Int): T =
    draw(ropeP, empty(x.rows, x.cols), Seq("heads" -> heads, "dim" -> headDim, "pos0" -> pos0), Seq("eps" -> eps, "theta" -> theta),
      Seq("X" -> x.tex, "Wn" -> w.tex))
  /** ATTENTION IN TILES of heads and rows: the scores of `headsAtOnce` heads and as many rows as `scoresAtOnce` bytes
   * hold, a texture used again by the next tile (all 16 heads of 400 tokens were 41 MB a layer, made and dropped
   * nineteen times a forward — a phone's driver freed them late and the tab died; at 4000 tokens they were a
   * gigabyte, past the tallest texture); each tile's pass writes its rows and its heads' columns of the one output */
  private def inTiles(rows: Int, nk: Int, heads: Int, kvHeads: Int, headDim: Int, pos0: Int, extra: (String, Int)*)(
      scoresP: js.Dynamic, scoreTextures: Seq[(String, js.Dynamic)])(
      attendP: js.Dynamic, attendTextures: Seq[(String, js.Dynamic)]): T =
    val np = (nk + 3) / 4 * 4
    val g = math.max(1, math.min(heads, headsAtOnce))
    val tile = math.max(1L, math.min(rows.toLong, scoresAtOnce / (16L * g * np / 4))).toInt
    val out = empty(rows, heads * headDim)
    val texels = heads * headDim / 4
    for t0 <- 0 until rows by tile; first <- 0 until heads by g do
      val gs = math.min(g, heads - first); val tn = math.min(tile, rows - t0)
      val ints = Seq("n" -> rows, "nk" -> nk, "np" -> np, "heads" -> heads, "kv" -> kvHeads, "dim" -> headDim,
        "pos0" -> pos0, "hg0" -> first, "G" -> gs, "t0" -> t0, "tn" -> tn) ++ extra
      val s = draw(scoresP, empty(tn * gs, np), ints, Seq("scale" -> (1.0 / math.sqrt(headDim)).toFloat), scoreTextures)
      // only the lines of the output this tile's rows lie on
      val from = t0 * texels / WIDTH; val until = ((t0 + tn) * texels + WIDTH - 1) / WIDTH
      gl.enable(SCISSOR); gl.scissor(0, from, WIDTH, until - from)
      try draw(attendP, out, ints, Nil, ("S" -> s.tex) +: attendTextures) finally gl.disable(SCISSOR)
      release(s)
    out
  private val SCISSOR = 0x0C11
  /** the bytes of a tile's scores: a sixth of the pool they return to (16 MB of the default 96, less on a phone).
   * Smaller is slower: ten attentions of 1000 rows 244 ms in one tile, 418 ms in tiles of 4 MB */
  private val scoresAtOnce = math.max(1L << 20, pooled / 6)
  def attention(q: T, k: T, v: T, heads: Int, kvHeads: Int, headDim: Int, pos0: Int): T =
    require(k.rows == pos0 + q.rows, s"k has ${k.rows} rows for $pos0 + ${q.rows}")
    inTiles(q.rows, k.rows, heads, kvHeads, headDim, pos0)(scoresP, Seq("Q" -> q.tex, "K" -> k.tex))(
      attendP, Seq("V" -> v.tex))
  def add(a: T, b: T): T = draw(addP, empty(a.rows, a.cols), Nil, Nil, Seq("A" -> a.tex, "B" -> b.tex))
  def swiglu(gate: T, up: T): T =
    draw(swigluP, empty(gate.rows, gate.cols), Nil, Nil, Seq("A" -> gate.tex, "B" -> up.tex))
  def concat(a: T, b: T): T =
    draw(concatP, empty(a.rows + b.rows, a.cols), Seq("na" -> (a.rows * a.cols / 4)), Nil, Seq("A" -> a.tex, "B" -> b.tex))
  def slice(x: T, from: Int, until: Int): T =
    draw(sliceP, empty(until - from, x.cols), Seq("off" -> from * x.cols / 4), Nil, Seq("X" -> x.tex))
  private lazy val gatherP = program(Glsl.gather)
  override def gather(x: T, at: Array[Int]): T =
    val rows = floats(at)
    val out = draw(gatherP, empty(at.length, x.cols), Seq("c4" -> x.cols / 4), Nil, Seq("X" -> x.tex, "AT" -> rows.tex))
    release(rows); out
  // PACKED SEGMENTS in one pass each, the prefix's keys and values read in place (a segment's copies of them are a
  // phone's memory gone): each row's segment start in a float texture
  private def rowStarts(starts: Array[Int], rows: Int): (T, Int) =
    val per = Array.tabulate(rows)(r => starts(starts.lastIndexWhere(_ <= r)).toFloat)
    val padded = (rows + 3) / 4 * 4
    (tensor(padded / 4, 4, per ++ Array.fill(padded - rows)(0f)), (starts :+ rows).sliding(2).map(p => p(1) - p(0)).max)
  override def headNormRopeSegments(x: T, w: T, heads: Int, headDim: Int, eps: Float, theta: Float, pos0: Int,
      starts: Array[Int], rows: Int): T =
    val (st, _) = rowStarts(starts, rows)
    val out = draw(ropeSegP, empty(x.rows, x.cols), Seq("heads" -> heads, "dim" -> headDim, "pos0" -> pos0),
      Seq("eps" -> eps, "theta" -> theta), Seq("X" -> x.tex, "Wn" -> w.tex, "ST" -> st.tex))
    release(st); out
  override def attentionSegments(q: T, kPre: T, vPre: T, k: T, v: T, heads: Int, kvHeads: Int, headDim: Int,
      pos0: Int, starts: Array[Int], rows: Int): T =
    val (st, longest) = rowStarts(starts, rows)
    val out = inTiles(rows, pos0 + longest, heads, kvHeads, headDim, pos0)(
      scoresSegP, Seq("Q" -> q.tex, "KP" -> kPre.tex, "K" -> k.tex, "ST" -> st.tex))(
      attendSegP, Seq("VP" -> vPre.tex, "V" -> v.tex, "ST" -> st.tex))
    release(st); out
  // THE TREE in one pass each (options as a trie): a row's depth, and its ancestors' rows by depth (root first)
  private lazy val ropeTreeP = program(Glsl.headNormRopeTree); private lazy val scoresTreeP = program(Glsl.scoresTree)
  private lazy val attendTreeP = program(Glsl.attendTree)
  override def treeFast: Boolean = true
  private def floats(values: Array[Int]): T =
    val padded = (values.length + 3) / 4 * 4
    tensor(padded / 4, 4, values.map(_.toFloat) ++ Array.fill(padded - values.length)(0f))
  override def headNormRopeTree(x: T, w: T, heads: Int, headDim: Int, eps: Float, theta: Float, pos0: Int,
      depth: Array[Int], rows: Int): T =
    val dt = floats(depth.take(rows))
    val out = draw(ropeTreeP, empty(x.rows, x.cols), Seq("heads" -> heads, "dim" -> headDim, "pos0" -> pos0),
      Seq("eps" -> eps, "theta" -> theta), Seq("X" -> x.tex, "Wn" -> w.tex, "D" -> dt.tex))
    release(dt); out
  override def attentionTree(q: T, kPre: T, vPre: T, k: T, v: T, heads: Int, kvHeads: Int, headDim: Int, pos0: Int,
      parent: Array[Int], rows: Int): T =
    def path(r: Int): List[Int] = if r < 0 then Nil else path(parent(r)) :+ r
    val paths = Array.tabulate(rows)(path)
    val dmax = paths.map(_.size).max
    val dt = floats(paths.map(_.size - 1))
    val an = floats(paths.flatMap(p => p.toArray ++ Array.fill(dmax - p.size)(0)))
    val out = inTiles(rows, pos0 + dmax, heads, kvHeads, headDim, pos0, "dmax" -> dmax)(
      scoresTreeP, Seq("Q" -> q.tex, "KP" -> kPre.tex, "K" -> k.tex, "D" -> dt.tex, "AN" -> an.tex))(
      attendTreeP, Seq("VP" -> vPre.tex, "V" -> v.tex, "D" -> dt.tex, "AN" -> an.tex))
    release(dt); release(an); out
  // the log-probability on the device: the logits, then a fragment a row (its max, its sum, its column); one texel a
  // row read back, where the vocabulary's logits would be (a phone reads back 600 KB a row else)
  override def logProbs(x: T, w: W, n: Int, columns: Array[Int])(using scala.concurrent.ExecutionContext)
      : Future[Array[Float]] =
    val lg = linear(x, w)
    val padded = (n + 3) / 4 * 4
    val ct = tensor(padded / 4, 4, Array.tabulate(padded)(i => if i < n then columns(i).toFloat else -1f))
    val out = draw(logProbP, empty(n, 4), Seq("cols" -> w.out), Nil, Seq("L" -> lg.tex, "C" -> ct.tex))
    release(lg); release(ct)
    val read = rows(out, 0 until n).map(_.map(_.head).toArray); release(out)
    read
  def rows(x: T, at: Seq[Int]): Future[Vector[Array[Float]]] =
    gl.bindFramebuffer(FB, fb)
    gl.framebufferTexture2D(FB, COLOR0, TEX, x.tex, 0)
    val all = new Float32Array(WIDTH * x.h * 4)
    gl.readPixels(0, 0, WIDTH, x.h, RGBA, FLOAT, all)
    Future.successful(at.toVector.map(r => all.subarray(r * x.cols, (r + 1) * x.cols).toArray))

object OnWebGl2:
  /** the device on WebGL2 — or why not: no WebGL2, no float render targets, textures too small, a shader refused */
  /** `pooled`: the bytes of textures kept for reuse (less on a phone) */
  def create(pooled: Long = 96L * 1048576, headsAtOnce: Int = 16): Either[String, OnWebGl2] =
    create(pooled, headsAtOnce, Long.MaxValue, false)
  def create(pooled: Long, headsAtOnce: Int, maximum: Long, compactCache: Boolean): Either[String, OnWebGl2] =
    try
      val canvas = g.document.createElement("canvas")
      val gl = canvas.getContext("webgl2")
      if gl == null || js.isUndefined(gl) then Left("this browser has no WebGL2 either")
      else if gl.getExtension("EXT_color_buffer_float") == null then
        Left("WebGL2 here has no float render targets (EXT_color_buffer_float)")
      else if gl.getParameter(0x0D33).asInstanceOf[Int] < 4096 then Left("WebGL2's textures are too small here")
      else
        val info = gl.getExtension("WEBGL_debug_renderer_info")
        val name = if info == null then gl.getParameter(0x1F01).toString
          else gl.getParameter(info.UNMASKED_RENDERER_WEBGL).toString
        Right(OnWebGl2(gl, name, pooled, headsAtOnce, maximum, compactCache))
    catch case e: Throwable => Left(s"WebGL2 failed: ${e.getMessage}")

  /** a float as IEEE half bits (round to nearest; the large to infinity, the tiny to zero) */
  def half(f: Float): Int =
    val b = java.lang.Float.floatToIntBits(f)
    val sign = (b >>> 16) & 0x8000; val e = ((b >>> 23) & 0xff) - 127 + 15; val m = b & 0x7fffff
    if e >= 31 then sign | 0x7c00
    else if e <= 0 then (if e < -10 then sign else sign | ((m | 0x800000) >>> (1 - e + 13)))
    else sign | (e << 10) | (m >>> 13) | (if (m & 0x1000) != 0 then 1 else 0)

/** THE SHADERS, in GLSL ES 3.00: a fragment a texel of the output, four values; `total` the output's texels */
object Glsl:
  val vertex: String = "#version 300 es\nvoid main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); " +
    "gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"
  private val head = """#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;
out vec4 o;
uniform int total;
ivec2 at(int i) { return ivec2(i & 2047, i >> 11); }
vec4 tex4(sampler2D s, int i) { return texelFetch(s, at(i), 0); }
float tex1(sampler2D s, int i) { return texelFetch(s, at(i >> 2), 0)[i & 3]; }
uint word(usampler2D s, int i) { return texelFetch(s, at(i >> 2), 0)[i & 3]; }
int idx() { ivec2 c = ivec2(gl_FragCoord.xy); return c.y * 2048 + c.x; }
"""
  val linear: String = head + """
uniform sampler2D X; uniform usampler2D Wd; uniform sampler2D S; uniform sampler2D B;
uniform int rows; uniform int inn; uniform int outn;
float dotRow(int oo, int r) {
  int groups = inn / 64; int perRow = inn / 8; int in4 = inn / 4;
  float a = 0.0;
  for (int gi = 0; gi < groups; gi++) {
    float s = tex1(S, oo * groups + gi); float b = tex1(B, oo * groups + gi);
    for (int k = 0; k < 8; k++) {
      uint w = word(Wd, oo * perRow + gi * 8 + k); int xb = r * in4 + gi * 16 + k * 2;
      vec4 x0 = tex4(X, xb); vec4 x1 = tex4(X, xb + 1);
      vec4 q0 = vec4(float(w & 15u), float((w >> 4u) & 15u), float((w >> 8u) & 15u), float((w >> 12u) & 15u));
      vec4 q1 = vec4(float((w >> 16u) & 15u), float((w >> 20u) & 15u), float((w >> 24u) & 15u), float(w >> 28u));
      a += dot(s * q0 + b, x0) + dot(s * q1 + b, x1);
    }
  }
  return a;
}
void main() {
  int i = idx(); if (i >= total) discard;
  int o4 = outn / 4; int r = i / o4; int oc = (i - r * o4) * 4;
  o = vec4(dotRow(oc, r), dotRow(oc + 1, r), dotRow(oc + 2, r), dotRow(oc + 3, r));
}"""
  /** THE SAME PRODUCT, ITS READS SHARED (a phone is bound by texture reads): the four outputs of a fragment read the
   * row of X once, not four times, and a group's eight words two texels at a time, not one word a texel — 32 reads a
   * group of 64 weights where `linear` made 96. Each output's sum in `linear`'s order: the same numbers */
  val linearShared: String = head + """
uniform sampler2D X; uniform usampler2D Wd; uniform sampler2D S; uniform sampler2D B;
uniform int rows; uniform int inn; uniform int outn;
void main() {
  int i = idx(); if (i >= total) discard;
  int o4 = outn / 4; int r = i / o4; int oc = (i - r * o4) * 4;
  int groups = inn / 64; int perRow = inn / 8; int in4 = inn / 4;
  vec4 acc = vec4(0.0);
  for (int gi = 0; gi < groups; gi++) {
    vec4 s = vec4(tex1(S, oc * groups + gi), tex1(S, (oc + 1) * groups + gi), tex1(S, (oc + 2) * groups + gi),
      tex1(S, (oc + 3) * groups + gi));
    vec4 b = vec4(tex1(B, oc * groups + gi), tex1(B, (oc + 1) * groups + gi), tex1(B, (oc + 2) * groups + gi),
      tex1(B, (oc + 3) * groups + gi));
    uvec4 wa[4]; uvec4 wb[4];
    for (int j = 0; j < 4; j++) {
      int t = ((oc + j) * perRow + gi * 8) >> 2;
      wa[j] = texelFetch(Wd, at(t), 0); wb[j] = texelFetch(Wd, at(t + 1), 0);
    }
    for (int k = 0; k < 8; k++) {
      int xb = r * in4 + gi * 16 + k * 2;
      vec4 x0 = tex4(X, xb); vec4 x1 = tex4(X, xb + 1);
      for (int j = 0; j < 4; j++) {
        uint w = k < 4 ? wa[j][k] : wb[j][k - 4];
        vec4 q0 = vec4(float(w & 15u), float((w >> 4u) & 15u), float((w >> 8u) & 15u), float((w >> 12u) & 15u));
        vec4 q1 = vec4(float((w >> 16u) & 15u), float((w >> 20u) & 15u), float((w >> 24u) & 15u), float(w >> 28u));
        acc[j] += dot(s[j] * q0 + b[j], x0) + dot(s[j] * q1 + b[j], x1);
      }
    }
  }
  o = acc;
}"""
  val rmsNorm: String = head + """
uniform sampler2D X; uniform sampler2D Wn; uniform int cols; uniform float eps;
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = cols / 4; int r = i / c4; int c = i - r * c4;
  float ss = 0.0;
  for (int k = 0; k < c4; k++) { vec4 v = tex4(X, r * c4 + k); ss += dot(v, v); }
  o = tex4(X, i) * inversesqrt(ss / float(cols) + eps) * tex4(Wn, c);
}"""
  val headNormRope: String = head + """
uniform sampler2D X; uniform sampler2D Wn; uniform int heads; uniform int dim; uniform float eps; uniform float theta;
uniform int pos0;
float ro(int r, int hd, int d, float s) {
  int hf = dim / 2; int base = r * heads * dim + hd * dim;
  int lo = d < hf ? d : d - hf;
  float x1 = tex1(X, base + lo) * s * tex1(Wn, lo); float x2 = tex1(X, base + lo + hf) * s * tex1(Wn, lo + hf);
  float a = float(pos0 + r) * pow(theta, -2.0 * float(lo) / float(dim));
  return d < hf ? x1 * cos(a) - x2 * sin(a) : x2 * cos(a) + x1 * sin(a);
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int r = i / c4; int c = (i - r * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  int base = r * c4 + hd * dim / 4; int h4 = dim / 4;
  float ss = 0.0;
  for (int k = 0; k < h4; k++) { vec4 v = tex4(X, base + k); ss += dot(v, v); }
  float s = inversesqrt(ss / float(dim) + eps);
  o = vec4(ro(r, hd, d, s), ro(r, hd, d + 1, s), ro(r, hd, d + 2, s), ro(r, hd, d + 3, s));
}"""
  /** the scores [n · heads, np]: s[t, h, j] = q[t, h] · k[j, kv(h)] scaled, -1e30 beyond the causal edge */
  val scores: String = head + """
uniform sampler2D Q; uniform sampler2D K; uniform int n; uniform int nk; uniform int np; uniform int heads;
uniform int kv; uniform int dim; uniform float scale; uniform int pos0; uniform int hg0; uniform int G;
uniform int t0; uniform int tn;
float score(int t, int hd, int j) {
  if (j > pos0 + t || j >= nk) return -1e30;
  int kvh = hd / (heads / kv); int qb = t * heads * dim / 4 + hd * dim / 4; int kb = j * kv * dim / 4 + kvh * dim / 4;
  float a = 0.0;
  for (int k = 0; k < dim / 4; k++) a += dot(tex4(Q, qb + k), tex4(K, kb + k));
  return a * scale;
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = np / 4; int row = i / c4; int j = (i - row * c4) * 4;
  int tr = row / G; int t = t0 + tr; int hd = hg0 + row - tr * G;
  o = vec4(score(t, hd, j), score(t, hd, j + 1), score(t, hd, j + 2), score(t, hd, j + 3));
}"""
  /** y[t, h, i..i+3] = softmax_j(s[t, h, j]) · v[j, kv(h), i..i+3] */
  val attend: String = head + """
uniform sampler2D S; uniform sampler2D V; uniform int n; uniform int nk; uniform int np; uniform int heads;
uniform int kv; uniform int dim; uniform int pos0; uniform int hg0; uniform int G;
uniform int t0; uniform int tn;
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int t = i / c4; int c = (i - t * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  if (hd < hg0 || hd >= hg0 + G || t < t0 || t >= t0 + tn) discard;
  int kvh = hd / (heads / kv); int row = ((t - t0) * G + hd - hg0) * np; int last = pos0 + t;
  float m = -1e30;
  for (int j = 0; j <= last; j++) m = max(m, tex1(S, row + j));
  float z = 0.0;
  for (int j = 0; j <= last; j++) z += exp(tex1(S, row + j) - m);
  vec4 acc = vec4(0.0);
  for (int j = 0; j <= last; j++) acc += exp(tex1(S, row + j) - m) / z * tex4(V, j * kv * dim / 4 + kvh * dim / 4 + d / 4);
  o = acc;
}"""
  /** the rotation of packed segments: the position pos0 + (r − the row's segment start) */
  val headNormRopeSegments: String = head + """
uniform sampler2D X; uniform sampler2D Wn; uniform sampler2D ST; uniform int heads; uniform int dim; uniform float eps;
uniform float theta; uniform int pos0;
float ro(int r, int hd, int d, float s) {
  int hf = dim / 2; int base = r * heads * dim + hd * dim;
  int lo = d < hf ? d : d - hf;
  float x1 = tex1(X, base + lo) * s * tex1(Wn, lo); float x2 = tex1(X, base + lo + hf) * s * tex1(Wn, lo + hf);
  float a = float(pos0 + r - int(tex1(ST, r))) * pow(theta, -2.0 * float(lo) / float(dim));
  return d < hf ? x1 * cos(a) - x2 * sin(a) : x2 * cos(a) + x1 * sin(a);
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int r = i / c4; int c = (i - r * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  int base = r * c4 + hd * dim / 4; int h4 = dim / 4;
  float ss = 0.0;
  for (int k = 0; k < h4; k++) { vec4 v = tex4(X, base + k); ss += dot(v, v); }
  float s = inversesqrt(ss / float(dim) + eps);
  o = vec4(ro(r, hd, d, s), ro(r, hd, d + 1, s), ro(r, hd, d + 2, s), ro(r, hd, d + 3, s));
}"""
  /** packed scores: key j < pos0 the prefix's row j, else the row's own segment's row up to itself */
  val scoresSegments: String = head + """
uniform sampler2D Q; uniform sampler2D KP; uniform sampler2D K; uniform sampler2D ST; uniform int n; uniform int nk;
uniform int np; uniform int heads; uniform int kv; uniform int dim; uniform float scale; uniform int pos0;
uniform int hg0; uniform int G;
uniform int t0; uniform int tn;
float score(int t, int hd, int j) {
  int st = int(tex1(ST, t));
  if (j > pos0 + t - st || j >= nk) return -1e30;
  int kvh = hd / (heads / kv); int qb = t * heads * dim / 4 + hd * dim / 4;
  float a = 0.0;
  if (j < pos0) { int kb = j * kv * dim / 4 + kvh * dim / 4; for (int k = 0; k < dim / 4; k++) a += dot(tex4(Q, qb + k), tex4(KP, kb + k)); }
  else { int kb = (st + j - pos0) * kv * dim / 4 + kvh * dim / 4; for (int k = 0; k < dim / 4; k++) a += dot(tex4(Q, qb + k), tex4(K, kb + k)); }
  return a * scale;
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = np / 4; int row = i / c4; int j = (i - row * c4) * 4;
  int tr = row / G; int t = t0 + tr; int hd = hg0 + row - tr * G;
  o = vec4(score(t, hd, j), score(t, hd, j + 1), score(t, hd, j + 2), score(t, hd, j + 3));
}"""
  /** packed attention: softmax over the prefix and the row's segment up to itself, their values */
  val attendSegments: String = head + """
uniform sampler2D S; uniform sampler2D VP; uniform sampler2D V; uniform sampler2D ST; uniform int n; uniform int nk;
uniform int np; uniform int heads; uniform int kv; uniform int dim; uniform int pos0; uniform int hg0; uniform int G;
uniform int t0; uniform int tn;
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int t = i / c4; int c = (i - t * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  if (hd < hg0 || hd >= hg0 + G || t < t0 || t >= t0 + tn) discard;
  int st = int(tex1(ST, t));
  int kvh = hd / (heads / kv); int row = ((t - t0) * G + hd - hg0) * np; int last = pos0 + t - st;
  float m = -1e30;
  for (int j = 0; j <= last; j++) m = max(m, tex1(S, row + j));
  float z = 0.0;
  for (int j = 0; j <= last; j++) z += exp(tex1(S, row + j) - m);
  vec4 acc = vec4(0.0);
  for (int j = 0; j <= last; j++) {
    vec4 vv = j < pos0 ? tex4(VP, j * kv * dim / 4 + kvh * dim / 4 + d / 4)
      : tex4(V, (st + j - pos0) * kv * dim / 4 + kvh * dim / 4 + d / 4);
    acc += exp(tex1(S, row + j) - m) / z * vv;
  }
  o = acc;
}"""
  /** THE TREE (options as a trie): a row's position pos0 + its depth D[r]; its ancestors' rows AN[r · dmax + d], root
   * first — the segments' shaders with "the row's segment" made "the row's path" */
  val headNormRopeTree: String = head + """
uniform sampler2D X; uniform sampler2D Wn; uniform sampler2D D; uniform int heads; uniform int dim; uniform float eps;
uniform float theta; uniform int pos0;
float ro(int r, int hd, int d, float s) {
  int hf = dim / 2; int base = r * heads * dim + hd * dim;
  int lo = d < hf ? d : d - hf;
  float x1 = tex1(X, base + lo) * s * tex1(Wn, lo); float x2 = tex1(X, base + lo + hf) * s * tex1(Wn, lo + hf);
  float a = float(pos0 + int(tex1(D, r))) * pow(theta, -2.0 * float(lo) / float(dim));
  return d < hf ? x1 * cos(a) - x2 * sin(a) : x2 * cos(a) + x1 * sin(a);
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int r = i / c4; int c = (i - r * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  int base = r * c4 + hd * dim / 4; int h4 = dim / 4;
  float ss = 0.0;
  for (int k = 0; k < h4; k++) { vec4 v = tex4(X, base + k); ss += dot(v, v); }
  float s = inversesqrt(ss / float(dim) + eps);
  o = vec4(ro(r, hd, d, s), ro(r, hd, d + 1, s), ro(r, hd, d + 2, s), ro(r, hd, d + 3, s));
}"""
  val scoresTree: String = head + """
uniform sampler2D Q; uniform sampler2D KP; uniform sampler2D K; uniform sampler2D D; uniform sampler2D AN;
uniform int n; uniform int nk; uniform int np; uniform int heads; uniform int kv; uniform int dim; uniform float scale;
uniform int pos0; uniform int hg0; uniform int G;
uniform int t0; uniform int tn; uniform int dmax;
float score(int t, int hd, int j) {
  int dp = int(tex1(D, t));
  if (j > pos0 + dp || j >= nk) return -1e30;
  int kvh = hd / (heads / kv); int qb = t * heads * dim / 4 + hd * dim / 4;
  float a = 0.0;
  if (j < pos0) { int kb = j * kv * dim / 4 + kvh * dim / 4; for (int k = 0; k < dim / 4; k++) a += dot(tex4(Q, qb + k), tex4(KP, kb + k)); }
  else { int an = int(tex1(AN, t * dmax + j - pos0)); int kb = an * kv * dim / 4 + kvh * dim / 4;
    for (int k = 0; k < dim / 4; k++) a += dot(tex4(Q, qb + k), tex4(K, kb + k)); }
  return a * scale;
}
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = np / 4; int row = i / c4; int j = (i - row * c4) * 4;
  int tr = row / G; int t = t0 + tr; int hd = hg0 + row - tr * G;
  o = vec4(score(t, hd, j), score(t, hd, j + 1), score(t, hd, j + 2), score(t, hd, j + 3));
}"""
  val attendTree: String = head + """
uniform sampler2D S; uniform sampler2D VP; uniform sampler2D V; uniform sampler2D D; uniform sampler2D AN;
uniform int n; uniform int nk; uniform int np; uniform int heads; uniform int kv; uniform int dim; uniform int pos0;
uniform int hg0; uniform int G;
uniform int t0; uniform int tn; uniform int dmax;
void main() {
  int i = idx(); if (i >= total) discard;
  int c4 = heads * dim / 4; int t = i / c4; int c = (i - t * c4) * 4; int hd = c / dim; int d = c - hd * dim;
  if (hd < hg0 || hd >= hg0 + G || t < t0 || t >= t0 + tn) discard;
  int kvh = hd / (heads / kv); int row = ((t - t0) * G + hd - hg0) * np; int last = pos0 + int(tex1(D, t));
  float m = -1e30;
  for (int j = 0; j <= last; j++) m = max(m, tex1(S, row + j));
  float z = 0.0;
  for (int j = 0; j <= last; j++) z += exp(tex1(S, row + j) - m);
  vec4 acc = vec4(0.0);
  for (int j = 0; j <= last; j++) {
    vec4 vv = j < pos0 ? tex4(VP, j * kv * dim / 4 + kvh * dim / 4 + d / 4)
      : tex4(V, int(tex1(AN, t * dmax + j - pos0)) * kv * dim / 4 + kvh * dim / 4 + d / 4);
    acc += exp(tex1(S, row + j) - m) / z * vv;
  }
  o = acc;
}"""
  /** o.x = log-softmax(L[r])[C[r]]: a fragment a row; a negative column: −1e30 */
  val logProb: String = head + """
uniform sampler2D L; uniform sampler2D C; uniform int cols;
void main() {
  int r = idx(); if (r >= total) discard;
  int c4 = cols / 4; float m = -1e30;
  for (int k = 0; k < c4; k++) { vec4 v = tex4(L, r * c4 + k); m = max(m, max(max(v.x, v.y), max(v.z, v.w))); }
  float z = 0.0;
  for (int k = 0; k < c4; k++) { vec4 v = exp(tex4(L, r * c4 + k) - m); z += v.x + v.y + v.z + v.w; }
  float c = tex1(C, r);
  float lp = c < 0.0 ? -1e30 : tex1(L, r * cols + int(c)) - m - log(z);
  o = vec4(lp, 0.0, 0.0, 0.0);
}"""
  private def elementwise(expr: String) = head + s"""
uniform sampler2D A; uniform sampler2D B;
void main() {
  int i = idx(); if (i >= total) discard;
  vec4 g = tex4(A, i); vec4 u = tex4(B, i);
  o = $expr;
}"""
  val add: String = elementwise("g + u")
  val swiglu: String = elementwise("g / (1.0 + exp(-g)) * u")
  val slice: String = head + """
uniform sampler2D X; uniform int off;
void main() { int i = idx(); if (i >= total) discard; o = tex4(X, i + off); }"""
  /** the rows AT[r] of X, in order: row r of the output, c4 texels a row */
  val gather: String = head + """
uniform sampler2D X; uniform sampler2D AT; uniform int c4;
void main() { int i = idx(); if (i >= total) discard; int r = i / c4; o = tex4(X, int(tex1(AT, r)) * c4 + i - r * c4); }"""
  /** the rows of A (na texels) then the rows of B */
  val concat: String = head + """
uniform sampler2D A; uniform sampler2D B; uniform int na;
void main() { int i = idx(); if (i >= total) discard; o = i < na ? tex4(A, i) : tex4(B, i - na); }"""
