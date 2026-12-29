package okay.llm.qwen.web

import okay.effects.json.Json
import okay.llm.compute.{Compute, OnCpu, OnWebGl2, OnWebGpu}
import okay.llm.qwen.{Qwen3Compute, Qwen3Config, Safetensors, Tokenizer}

import scala.concurrent.Future
import scala.scalajs.concurrent.JSExecutionContext.Implicits.queue
import scala.scalajs.js
import scala.scalajs.js.Dynamic.global as g
import scala.scalajs.js.typedarray.*

/**
 * THE PAGE'S SELF-TEST (browser/index.html, `?model=<dir url>`): the model's files fetched (config.json,
 * tokenizer.json, model.safetensors), a prompt tokenized in the page, the forward on WebGPU and on WebGL2 against
 * the CPU handler in the same page — the states after the last layer at the first and the last position, the
 * logits, the next token — the largest difference and the time of each, written into the page (#selftest).
 */
object Selftest:
  def main(args: Array[String]): Unit =
    val out = g.document.createElement("pre"); out.id = "selftest"
    g.document.body.appendChild(out)
    def say(s: String): Unit = { out.textContent = out.textContent.toString + s + "\n"; println(s) }
    val now = () => g.performance.now().asInstanceOf[Double]
    val params = js.Dynamic.newInstance(g.URLSearchParams)(g.location.search)
    val dir = Option(params.get("model").asInstanceOf[String]).getOrElse("model")
    def fetch(name: String): Future[ArrayBuffer] =
      g.fetch(s"$dir/$name").asInstanceOf[js.Promise[js.Dynamic]].toFuture.flatMap { r =>
        if !r.ok.asInstanceOf[Boolean] then Future.failed(IllegalStateException(s"$name: HTTP ${r.status}"))
        else r.arrayBuffer().asInstanceOf[js.Promise[ArrayBuffer]].toFuture
      }
    def text(ab: ArrayBuffer): String = js.Dynamic.newInstance(g.TextDecoder)().decode(ab).asInstanceOf[String]
    // `?attention=<rows>`: no model, ten layers' attentions at Qwen3-0.6B's shape on each device — the time, and the
    // memory held when they are read back (WebGL2: at most), the inputs with it
    val alone = Option(params.get("attention").asInstanceOf[String]).map(_.toInt)
    def bench(d: Compute, held: () => Long, rows: Int): Future[Array[Float]] =
      val (heads, kv, dim) = (16, 8, 128)
      val rnd = new java.util.Random(1)
      def noise(h: Int) = d.tensor(rows, h * dim, Array.fill(rows * h * dim)(rnd.nextGaussian.toFloat))
      val (q, k, v) = (noise(heads), noise(kv), noise(kv))
      def once(): Future[(Double, Long, Array[Float])] =
        val t0 = now()
        val last = (1 to 10).map { i =>
          val y = d.attention(q, k, v, heads, kv, dim)
          if i < 10 then d.release(y)
          y
        }.last
        val most = held()
        d.rows(last, Seq(rows - 1)).map { y => d.release(last); (now() - t0, most, y.head) }
      for _ <- once(); a <- once(); b <- once(); c <- once()
      yield
        say(f"${d.api} ten attentions of $rows rows: ${Seq(a, b, c).map(_._1).min}%.0f ms, " +
          f"${a._2 / 1048576}%d MB held")
        a._3
    if alone.isDefined then
      (for
        gpu <- OnWebGpu.create()
        a <- gpu.fold(w => { say(w); Future.successful(Array.empty[Float]) }, d => bench(d, () => d.bytes, alone.get))
        b <- OnWebGl2.create().fold(w => { say(w); Future.successful(Array.empty[Float]) },
          d => bench(d, () => d.peakBytes, alone.get))
        same = a.isEmpty || b.isEmpty || a.zip(b).forall((x, y) => math.abs(x - y) < 1e-3f)
        _ = say(s"the last row on the two: ${if same then "the same" else "DIFFERENT"}")
      yield say(if same then "selftest: done" else "selftest: failed: the devices differ"))
        .recover { case e => say(s"selftest: failed: $e") }
    else (for
      configText <- fetch("config.json").map(text)
      tokText <- fetch("tokenizer.json").map(text)
      model <- fetch("model.safetensors")
      config = Qwen3Config.parse(configText)
      tok = Tokenizer.fromJson(Json.fromText(tokText))
      st = new Safetensors(TypedArrayBuffer.wrap(model))
      prompt = "<|im_start|>user\nHow many rows have country = France?<|im_end|>\n<|im_start|>assistant\n"
      ids = tok.encode(prompt)
      _ = say(s"model: ${config.layers} layers, ${model.byteLength / 1048576} MB; the prompt ${ids.length} tokens: " +
        ids.mkString(" "))
      at = Seq(0, ids.length - 1)
      run = (c: Compute) =>
        val t0 = now(); val m = Qwen3Compute(c, st, config); val t1 = now()
        m.forward(ids, config.layers, at, withLogits = true).flatMap { case (states, logits) =>
          val t2 = now()
          val next = logits.indexOf(logits.max)
          say(f"${c.api}: weights up ${(t1 - t0) / 1000}%.1f s, forward ${(t2 - t1) / 1000}%.1f s; next token $next " +
            s"'${tok.decode(Seq(next))}'")
          // THE CACHE'S LAW on this device: the first 12 tokens run and kept, the rest after them — the same states
          // and logits as the whole at once
          (for
            (_, _, cache) <- m.run(ids.take(12), config.layers, Nil, withLogits = false, None, keep = true)
            (s2, l2, _) <- m.run(ids, config.layers, at, withLogits = true, cache, keep = false)
          yield
            val sd = states.zip(s2).map((a, b) => a.zip(b).map((x, y) => math.abs(x - y)).max)
            val ld = logits.zip(l2).map((x, y) => math.abs(x - y)).max
            say(f"${c.api} cache vs whole: states' max abs diff ${sd.mkString(" ")}; logits' $ld%.4f; " +
              s"next ${if l2.indexOf(l2.max) == next then "the same" else "DIFFERENT"}")
            cache.foreach(_.free())
            if !(sd.forall(_ < 0.05f) && ld < 0.1f) then throw IllegalStateException(s"${c.api}: the cache differs")
            (states, logits, next))
        }
      cpu <- run(OnCpu())
      check = (name: String, got: (Vector[Array[Float]], Array[Float], Int)) =>
        val sd = cpu._1.zip(got._1).map((a, b) => a.zip(b).map((x, y) => math.abs(x - y)).max)
        val ld = cpu._2.zip(got._2).map((x, y) => math.abs(x - y)).max
        val scale = cpu._1.map(_.map(math.abs).max).max
        say(f"$name vs CPU: states' max abs diff ${sd.mkString(" ")} (the states' max $scale%.0f); logits' $ld%.3f; " +
          s"next token ${if got._3 == cpu._3 then "the same" else "DIFFERENT"}")
        sd.forall(_ < 0.02f * scale + 0.05f) && ld < 0.5f && got._3 == cpu._3
      // THE OPTIONS WEIGHED PACKED on a device (one forward, the log-probabilities on the device) against the CPU's
      weigh = (c: Compute) =>
        val m = Qwen3Compute(c, st, config)
        // three options, then sixty more (a frame line's many): the packed ops must hold them all at once
        val options = Vector(ids.slice(3, 5), ids.slice(5, 6), ids.slice(6, 10)) ++
          (0 until 60).map(i => ids.slice(i % 8, i % 8 + 1 + i % 5))
        m.run(ids.init, config.layers, Nil, withLogits = false, None, keep = true).flatMap { (_, _, cache) =>
          val t0 = now()
          m.score(cache.get, ids.last, options).map { s => cache.foreach(_.free()); (s, now() - t0) } }
      cpuWeighed <- weigh(OnCpu())
      weighs = (name: String, got: (Vector[Double], Double)) =>
        val d = got._1.zip(cpuWeighed._1).map((a, b) => math.abs(a - b)).max
        val said = got._1.take(3).map(x => f"$x%.3f").mkString(" ") + s" … (${got._1.size} options)"
        say(f"$name packed weighing: $said in ${got._2}%.0f ms; vs CPU max diff $d%.4f")
        d < 0.1
      // THE ATTENTIONS ALONE, on noise longer than a tile (64 keys on WebGPU, a texture of scores on WebGL2): after a
      // prefix, in segments, over a tree — against the CPU's
      attends = (c: Compute, rows: Int) =>
        val (heads, kv, dim, pos0) = (8, 4, 128, 70)
        val rnd = new java.util.Random(1)
        val made = Vector((rows, heads), (pos0 + rows, kv), (pos0 + rows, kv), (pos0, kv), (pos0, kv),
          (rows, kv), (rows, kv))
          .map((r, h) => (r, h * dim, Array.fill(r * h * dim)(rnd.nextGaussian.toFloat)))
        val starts = Array(0, 3, rows / 2)
        val parent = Array.tabulate(rows)(r => if r % 40 == 0 then -1 else if r % 7 == 0 then r - 2 else r - 1)
        def on(d: Compute): Vector[Future[Vector[Array[Float]]]] =
          val Vector(q, k, v, kp, vp, ks, vs) = made.map((r, w, x) => d.tensor(r, w, x)): @unchecked
          val tree = if c.treeFast then Vector(d.attentionTree(q, kp, vp, ks, vs, heads, kv, dim, pos0, parent, rows))
            else Vector.empty
          (Vector(d.attention(q, k, v, heads, kv, dim, pos0),
            d.attentionSegments(q, kp, vp, ks, vs, heads, kv, dim, pos0, starts, rows)) ++ tree)
            .map(d.rows(_, 0 until rows))
        val t0 = now()
        Future.sequence(on(c)).flatMap { got =>
          val ms = now() - t0
          Future.sequence(on(OnCpu())).map { want =>
            val d = got.zip(want).map((a, b) => a.zip(b).map((x, y) => x.zip(y).map((p, r) => math.abs(p - r)).max).max)
            say(f"${c.api} attention, $rows rows after $pos0: whole, segments, tree vs CPU max diff " +
              f"${d.mkString(" ")}, $ms%.0f ms")
            d.forall(_ < 1e-3f) } }
      gpu <- OnWebGpu.create()
      okGpu <- gpu.fold(why => { say(s"WebGPU: $why"); Future.successful(true) },
        d => { say(s"WebGPU: ${d.adapter}"); run(d).map(check("WebGPU", _)).flatMap(ok =>
          weigh(d).map(w => ok && weighs("WebGPU", w))).flatMap(ok => attends(d, 300).map(_ && ok)) })
      // a small pool, four heads at once: the attentions below go in tiles of heads and of rows
      gl = OnWebGl2.create(pooled = 6L * 1048576, headsAtOnce = 4)
      okGl <- gl.fold(why => { say(s"WebGL2: $why"); Future.successful(true) },
        d => { say(s"WebGL2: ${d.adapter}"); run(d).map(check("WebGL2", _)).flatMap(ok =>
          weigh(d).map(w => ok && weighs("WebGL2", w))).flatMap(ok => attends(d, 300).map(_ && ok)) })
    yield say(if okGpu && okGl then "selftest: done" else "selftest: failed: a device differs from the CPU"))
      .recover { case e => say(s"selftest: failed: $e"); e.printStackTrace() }
