structure Tests = struct open Harness structure G = Gp
fun run () = let
  (* --- single training point: closed-form GP mean is non-circular ---
     With one point (x0,y0), K = [[1+jitter]], alpha = y0/(1+jitter) ~ y0,
     so mean(xq) = y0 * rbf(l, xq, x0).  At x0 this is y0; at xq=1, l=1,
     x0=0, y0=2  ->  2 * exp(-0.5) = 1.213061... *)
  val () = section "single-point closed form"
  val p1 = G.predict [0.0] [2.0] [0.0, 1.0, 2.0] 1.0
  val () = checkRealTol 1E~6 "at training point" (2.0, List.nth (p1, 0))
  val () = checkRealTol 1E~6 "2*exp(-1/2)"      (2.0 * Math.exp (~0.5), List.nth (p1, 1))
  val () = checkRealTol 1E~6 "2*exp(-2)"        (2.0 * Math.exp (~2.0), List.nth (p1, 2))

  (* --- interpolation: at training inputs the posterior mean reproduces ys ---
     A plain kernel-weighted sum (the old stub) would NOT reproduce these,
     because neighbouring basis functions overlap; only inverting K does. *)
  val () = section "interpolates training data"
  val xs = [0.0, 1.0, 2.0, 3.0]
  val ys = [0.0, 1.0, 0.0, ~1.0]
  val pred = G.predict xs ys xs 1.0
  val () = checkRealTol 1E~5 "f(0)=0"  (0.0,  List.nth (pred, 0))
  val () = checkRealTol 1E~5 "f(1)=1"  (1.0,  List.nth (pred, 1))
  val () = checkRealTol 1E~5 "f(2)=0"  (0.0,  List.nth (pred, 2))
  val () = checkRealTol 1E~5 "f(3)=-1" (~1.0, List.nth (pred, 3))

  (* --- smoothness: a query between training points stays bounded by the
     surrounding targets (sanity, not a tautology) --- *)
  val () = section "interpolant stays bounded between knots"
  val mid = List.nth (G.predict xs ys [1.5] 1.0, 0)
  val () = check "0 <= f(1.5) <= 1" (mid >= ~0.01 andalso mid <= 1.01)

  (* --- posterior variance: at a (near) noise-free training point the latent
     variance collapses to ~0; far from data it approaches the prior k(x,x)=1 --- *)
  val () = section "predictVar: variance shrinks at data, grows away"
  val kern = G.rbf 1.0
  val pv = G.predictVar kern 1.0E~8 xs ys [1.0, 100.0]
  val atData = List.nth (pv, 0)
  val farAway = List.nth (pv, 1)
  (* mean at training point ~ y(1) = 1 *)
  val () = checkRealTol 1E~4 "mean at x=1" (1.0, #mean atData)
  val () = check "var at data ~ 0" (#var atData >= ~1E~6 andalso #var atData <= 1E~3)
  val () = checkRealTol 1E~3 "var far away ~ prior 1" (1.0, #var farAway)

  (* --- mean from predictVar matches the legacy predict (same kernel, tiny noise) --- *)
  val () = section "predictVar mean agrees with predict"
  val q = [0.5, 1.5, 2.5]
  val m1 = G.predict xs ys q 1.0
  val m2 = List.map #mean (G.predictVar kern 1.0E~9 xs ys q)
  val () = checkRealTol 1E~4 "q0" (List.nth (m1,0), List.nth (m2,0))
  val () = checkRealTol 1E~4 "q1" (List.nth (m1,1), List.nth (m2,1))
  val () = checkRealTol 1E~4 "q2" (List.nth (m1,2), List.nth (m2,2))

  (* --- log marginal likelihood: finite, and a length-scale that fits the data
     better gives a higher (less negative) value than a clearly wrong one --- *)
  val () = section "logMarginalLikelihood"
  val lmlGood = G.logMarginalLikelihood (G.rbf 1.0) 1.0E~2 xs ys
  val lmlBad  = G.logMarginalLikelihood (G.rbf 0.01) 1.0E~2 xs ys
  val () = check "lml is finite" (Real.isFinite lmlGood)
  val () = check "better length-scale -> higher lml" (lmlGood > lmlBad)

  (* --- matern32 is a valid kernel: 1 at zero distance, decreasing, positive --- *)
  val () = section "matern32 kernel shape"
  val mk = G.matern32 1.0
  val () = checkRealTol 1E~9 "k(x,x)=1" (1.0, mk 2.0 2.0)
  val () = check "k decreases with distance" (mk 0.0 1.0 > mk 0.0 2.0)
  val () = check "k stays positive" (mk 0.0 5.0 > 0.0)
  (* GP with matern kernel still (near) interpolates noise-free data *)
  val pm = G.predictVar mk 1.0E~8 xs ys xs
  val () = checkRealTol 1E~3 "matern mean f(1)=1" (1.0, #mean (List.nth (pm, 1)))
  (* --- ill-conditioned Gram matrix: the variance must not go negative --- *)
  val () = section "predictVar: variance on an ill-conditioned kernel matrix"
  val xs8 = List.tabulate (8, real)
  val ill = G.predictVar (G.rbf 5.0) 1E~12 xs8 (List.map Math.sin xs8)
              (List.tabulate (15, fn i => 0.5 * real i))
  val () = check "no variance is negative" (List.all (fn p => #var p >= 0.0) ill)
  val () = check "variance at x=1 is at most the noise"
                 (#var (List.nth (ill, 2)) <= 1E~11)
  (* n = 1: mean = y k / (1 + s), var = 1 - k^2 / (1 + s) *)
  val one = List.hd (G.predictVar kern 0.5 [0.0] [2.0] [1.0])
  val () = checkRealTol 1E~12 "one point, mean" (2.0 * Math.exp (~0.5) / 1.5, #mean one)
  val () = checkRealTol 1E~12 "one point, var" (1.0 - Math.exp (~1.0) / 1.5, #var one)

  (* --- the amplitude of the kernel must not matter --- *)
  val () = section "small-amplitude kernels"
  fun tiny a b = 1E~10 * G.rbf 1.0 a b
  val sm = List.hd (G.predictVar tiny 1E~12 [0.0] [1E~5] [0.0])
  (* mean = 1e-5 / 1.01, var = 1e-10 - 1e-20 / 1.01e-10 *)
  val () = checkRealTol 1E~12 "mean" (1E~5 / 1.01, #mean sm)
  val () = checkRealTol 1E~18 "var" (1E~12 / 1.01, #var sm)
  (* -y^2/(2 c) - ln c / 2 - ln (2 pi) / 2 with c = 1.01e-10 *)
  val () = checkRealTol 1E~9 "log marginal likelihood"
             (~0.5 / 1.01 - 0.5 * Math.ln 1.01E~10 - 0.5 * Math.ln (2.0 * Math.pi),
              G.logMarginalLikelihood tiny 1E~12 [0.0] [1E~5])
  (* scaling kernel and noise by c and ys by sqrt c scales mean and var *)
  val big = G.predictVar kern 0.01 xs ys [0.5]
  val lit = G.predictVar tiny 1E~12 xs (List.map (fn y => 1E~5 * y) ys) [0.5]
  val () = checkRealTol 1E~9 "scaled mean" (#mean (List.hd big), 1E5 * #mean (List.hd lit))
  val () = checkRealTol 1E~9 "scaled var" (#var (List.hd big), 1E10 * #var (List.hd lit))

  (* --- prior variances of very different size --- *)
  val () = section "kernel with a widely varying diagonal"
  fun brownian a b = Real.min (a, b)
  (* without noise the mean at a training point is its y, and the variance 0 *)
  val bm = List.hd (G.predictVar brownian 0.0 [1E~6, 1E12] [1E~3, 1E6] [1E~6])
  val () = checkRealTol 1E~12 "mean at a small-variance point" (1E~3, #mean bm)
  val () = checkRealTol 1E~12 "variance at a small-variance point" (0.0, #var bm)
  (* determinant 1e6 and y^T K^-1 y = 2, both up to about 1e-9 *)
  val () = checkRealTol 1E~8 "log marginal likelihood"
             (~1.0 - 0.5 * Math.ln 1E6 - Math.ln (2.0 * Math.pi),
              G.logMarginalLikelihood brownian 0.0 [1E12, 1E~6] [1E6, 1E~3])

  (* --- limits of the length-scale --- *)
  val () = section "rbf length-scale limits"
  val () = checkRealTol 0.0 "zero length, distinct points" (0.0, G.rbf 0.0 0.0 1.0)
  val () = checkRealTol 0.0 "zero length, equal points" (1.0, G.rbf 0.0 1.0 1.0)
  val () = checkRealTol 0.0 "negative length acts as its absolute value"
             (G.rbf 2.0 0.0 1.0, G.rbf ~2.0 0.0 1.0)
  val () = checkRealTol 0.0 "infinite length" (1.0, G.rbf Real.posInf 0.0 1.0)
  val () = checkRealTol 1E~6 "predict, zero length, at a training point"
             (2.0, List.hd (G.predict [0.0] [2.0] [0.0] 0.0))

  (* --- parameters outside their domain --- *)
  val () = section "invalid parameters"
  fun invalid name f =
    check name ((ignore (f ()); false) handle G.Invalid _ => true | _ => false)
  fun notPD name f =
    check name ((ignore (f ()); false) handle G.NotPositiveDefinite => true | _ => false)
  val nan = Real.posInf - Real.posInf
  val () = invalid "matern32, negative length" (fn () => G.matern32 ~1.0 0.0 1.0)
  val () = invalid "matern32, zero length" (fn () => G.matern32 0.0 0.0 1.0)
  val () = invalid "matern32, NaN length" (fn () => G.matern32 nan 0.0 1.0)
  val () = invalid "rbf, NaN length" (fn () => G.rbf nan 0.0 1.0)
  val () = invalid "predictVar, negative noise" (fn () => G.predictVar kern ~0.5 xs ys [0.0])
  val () = invalid "predictVar, NaN noise" (fn () => G.predictVar kern nan xs ys [0.0])
  val () = invalid "logMarginalLikelihood, negative noise"
             (fn () => G.logMarginalLikelihood kern ~0.5 xs ys)
  val () = notPD "predictVar, repeated x without noise"
             (fn () => G.predictVar kern 0.0 [1.0, 1.0] [2.0, 2.0] [1.0])
  val () = notPD "logMarginalLikelihood, repeated x without noise"
             (fn () => G.logMarginalLikelihood kern 0.0 [1.0, 1.0] [2.0, 2.0])
  val () = checkRealTol 1E~12 "zero noise is allowed"
             (2.0, #mean (List.hd (G.predictVar kern 0.0 [0.0] [2.0] [0.0])))
  (* Poly/ML 5.9.2 reads 2.220446049250313E~16, once the constant here, as half. *)
  (* with k(0,1) = 1 - 2^-52 the second pivot is 2^-51, below 3 * 2^-52 *)
  fun close a b = if Real.== (a, b) then 1.0 else if a + b > 1.5 then 0.0
                  else 1.0 - 1.0 / 4503599627370496.0
  val () = notPD "pivot of twice the machine epsilon"
             (fn () => G.predictVar close 0.0 [0.0, 1.0, 2.0] [1.0, 1.0, 1.0] [0.0])
in Harness.run () end end
