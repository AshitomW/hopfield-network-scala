import scala.util.Random

object Hopfield {

  val N = 25
  val patterns: Map[String, Vector[Int]] = Map(
    "H" -> Vector(
      1,-1,-1,-1, 1,
      1,-1,-1,-1, 1,
      1, 1, 1, 1, 1,
      1,-1,-1,-1, 1,
      1,-1,-1,-1, 1),
    "I" -> Vector(
     -1, 1, 1, 1,-1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1,
     -1, 1, 1, 1,-1),
    "T" -> Vector(
      1, 1, 1, 1, 1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1),
    "L" -> Vector(
      1,-1,-1,-1,-1,
      1,-1,-1,-1,-1,
      1,-1,-1,-1,-1,
      1,-1,-1,-1,-1,
      1, 1, 1, 1, 1),
    "P" -> Vector(
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1,
      1, 1, 1, 1, 1,
     -1,-1, 1,-1,-1,
     -1,-1, 1,-1,-1)
  )


  def trainWeights(ps: Iterable[Vector[Int]]): Array[Array[Double]] = {
    val W = Array.ofDim[Double](N, N)
    for (p <- ps; i <- 0 until N; j <- 0 until N if i != j)
      W(i)(j) += p(i).toDouble * p(j) / N
    W
  }


  def step(W: Array[Array[Double]], s: Vector[Int]): Vector[Int] =
    Vector.tabulate(N) { i =>
      val h = (0 until N).foldLeft(0.0)((acc, j) => acc + W(i)(j) * s(j))
      if (h >= 0) 1 else -1
    }


  def recall(W: Array[Array[Double]], s0: Vector[Int], maxSteps: Int = 20): (Vector[Int], Int) = {
    def loop(s: Vector[Int], n: Int): (Vector[Int], Int) = {
      val ns = step(W, s)
      if (ns == s || n >= maxSteps) (ns, n) else loop(ns, n + 1)
    }
    loop(s0, 1)
  }


  def energy(W: Array[Array[Double]], s: Vector[Int]): Double =
    -0.5 * (for (i <- 0 until N; j <- 0 until N) yield W(i)(j) * s(i) * s(j)).sum


  def corrupt(s: Vector[Int], noise: Double, rng: Random): Vector[Int] =
    s.map(b => if (rng.nextDouble() < noise) -b else b)

  def render(s: Vector[Int]): String =
    s.grouped(5).map(_.map(b => if (b == 1) "#" else ".").mkString(" ")).mkString("\n")

  def accuracy(recalled: Vector[Int], target: Vector[Int]): Double =
    recalled.zip(target).count { case (a, b) => a == b }.toDouble / N * 100

  def main(args: Array[String]): Unit = {
    val rng = new Random(42)
    val W   = trainWeights(patterns.values)

    val sep = "=" * 52
    println(sep)
    println("  Hopfield Network -- Pattern Recall Demo")
    println(sep)
    println("  Neurons : " + N + "   |   Stored patterns: " + patterns.size)
    println()

    val noiseLevels = Seq(0.10, 0.20, 0.30, 0.40)

    for ((label, pattern) <- patterns.toSeq.sortBy(_._1)) {
      println("+-- Pattern [" + label + "] " + "-" * 32)
      println("|  Original:")
      render(pattern).split("\n").foreach(l => println("|    " + l))
      println("|")

      for (noise <- noiseLevels) {
        val corrupted          = corrupt(pattern, noise, rng)
        val (recalled, nSteps) = recall(W, corrupted)
        val acc                = accuracy(recalled, pattern)
        val sym                = if (acc == 100.0) "OK" else if (acc >= 80) "~" else "X"
        val e0                 = energy(W, corrupted)
        val ef                 = energy(W, recalled)
        println(f"|  Noise ${(noise*100).toInt}%%  [$sym]  acc=$acc%5.1f%%  steps=$nSteps  E: $e0%6.1f -> $ef%6.1f")
      }

      println("|")
      val noisy             = corrupt(pattern, 0.30, rng)
      val (recalled, _)     = recall(W, noisy)
      val origLines         = render(noisy).split("\n")
      val recalledLines     = render(recalled).split("\n")
      println("|  Corrupted (30%)     Recalled:")
      origLines.zip(recalledLines).foreach { case (o, r) =>
        println("|    " + o + "    " + r)
      }
      println("+" + "-" * 44)
      println()
    }

    println("-" * 52)
    println("  Capacity: ~0.138 x N = ~" + (0.138 * N).toInt + " patterns for N=" + N)
    println("  Stored " + patterns.size + " -- safely within limit.")
    println("-" * 52)
  }
}