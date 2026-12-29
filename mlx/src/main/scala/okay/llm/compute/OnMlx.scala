package okay.llm.compute

import mlx.{Arr, Dtype, Scope}
import mlx.Mlx

import scala.concurrent.Future

/**
 * `Compute` ON APPLE'S GPU through mlx-scala: the fourth handler of the one forward (`Qwen3Compute`), beside the
 * CPU, WebGPU and WebGL2 — so the JVM runs the SAME program as the browser, and mlx-scala's own forward is no longer
 * a second implementation the laws must bridge. Thin: every op is one of MLX's (quantized matmul in MLX's own
 * layout, rms_norm, rope, the fused causal attention). Tensors are
 * float32 arrays owned by the handler's scope; `release` frees one, `close` all.
 */
final class OnMlx extends Compute:
  type T = Arr
  type W = (Arr, Arr, Arr)
  private given s: Scope = new Scope
  def api: String = "mlx"

  def tensor(rows: Int, cols: Int, data: Array[Float]): T = Mlx.floats(data, rows, cols)
  def quantized(q: QLinear): W =
    (Mlx.astype(Mlx.ints(q.words, q.out, q.in / 8), Dtype.UInt32), Mlx.floats(q.scales, q.out, q.groups), Mlx.floats(q.biases, q.out, q.groups))
  def linear(x: T, w: W): T = Mlx.quantizedMatmul(x, w._1, w._2, w._3, transpose = true, groupSize = 64, bits = 4)
  // THE INTERMEDIATES OF AN OP FREED AT ONCE: MLX arrays are lazy and reference each other, so our handle on a
  // reshape or a transpose can go the moment the op's result holds it — else a reading of a hundred questions grows
  // without bound (the bench was killed at 137)
  private def freeing[A](f: scala.collection.mutable.ArrayBuffer[Arr] => A): A =
    val temps = scala.collection.mutable.ArrayBuffer.empty[Arr]
    try f(temps) finally temps.foreach(s.release)
  def rmsNorm(x: T, w: T, eps: Float): T = freeing { t =>
    val w1 = Mlx.reshape(w, w.dim(1)); t += w1
    Mlx.rmsNorm(x, w1, eps) }
  def headNormRope(x: T, w: T, heads: Int, headDim: Int, eps: Float, theta: Float, pos0: Int): T = freeing { t =>
    val rows = x.dim(0)
    val h = Mlx.reshape(x, rows, heads, headDim); val w1 = Mlx.reshape(w, headDim); t ++= Seq(h, w1)
    val normed = Mlx.rmsNorm(h, w1, eps); t += normed
    val byHead = Mlx.transpose(normed, 1, 0, 2); t += byHead // heads × rows × headDim: the sequence axis before the dims, as rope wants
    val roped = Mlx.rope(byHead, headDim, traditional = false, base = theta, scale = 1f, offset = pos0); t += roped
    val back = Mlx.transpose(roped, 1, 0, 2); t += back
    Mlx.reshape(back, rows, heads * headDim) }
  // MLX's fused kernel: tiles and a running softmax, no matrix of scores and no mask made
  def attention(q: T, k: T, v: T, heads: Int, kvHeads: Int, headDim: Int, pos0: Int): T = freeing { t =>
    def byHead(x: Arr, hs: Int): Arr =
      val a = Mlx.reshape(x, 1, x.dim(0), hs, headDim); val b = Mlx.transpose(a, 0, 2, 1, 3); t ++= Seq(a, b); b
    val scale = 1f / math.sqrt(headDim.toDouble).toFloat
    val out = Mlx.attention(byHead(q, heads), byHead(k, kvHeads), byHead(v, kvHeads), scale, causal = true)
    val back = Mlx.transpose(out, 0, 2, 1, 3); t ++= Seq(out, back)
    Mlx.reshape(back, q.dim(0), heads * headDim) }
  def concat(a: T, b: T): T = Mlx.concatenate(Seq(a, b), 0)
  def add(a: T, b: T): T = Mlx.add(a, b)
  def swiglu(gate: T, up: T): T = freeing { t => val g = Mlx.silu(gate); t += g; Mlx.multiply(g, up) }
  def slice(x: T, from: Int, until: Int): T = Mlx.slice(x, Seq(from, 0), Seq(until, x.dim(1)))
  def rows(x: T, at: Seq[Int]): Future[Vector[Array[Float]]] = freeing { t =>
    val cols = x.dim(1); val f = Mlx.astype(x, Dtype.Float32); t += f
    val all = f.eval().toFloats
    Future.successful(at.toVector.map(i => all.slice(i * cols, (i + 1) * cols))) }
  // the log-probability on the device: the logits, their log-sum-exp along the row, the column picked; one float a row
  override def logProbs(x: T, w: W, n: Int, columns: Array[Int])(using scala.concurrent.ExecutionContext)
      : Future[Array[Float]] = freeing { t =>
    val lg = linear(x, w); val lse = Mlx.logsumexp(lg, 1, keepdims = true); t ++= Seq(lg, lse)
    val idx = Mlx.ints(columns.map(math.max(_, 0)), n, 1); val picked = Mlx.takeAlong(lg, idx, 1); t ++= Seq(idx, picked)
    val lp = Mlx.subtract(picked, lse); t += lp
    val out = Mlx.astype(lp, Dtype.Float32); t += out
    val got = out.eval().toFloats
    Future.successful(got.indices.map(i => if columns(i) < 0 then Float.NegativeInfinity else got(i)).toArray) }
  def release(x: T): Unit = s.release(x)
  /** every tensor freed */
  override def close(): Unit = s.close()
