structure Gp :> GP =
struct
  type kernel = real -> real -> real

  exception Invalid of string
  exception NotPositiveDefinite

  fun checkLength ok =
    if ok then () else raise Invalid "length-scale out of range"

  fun checkNoise s =
    if Real.isFinite s andalso s >= 0.0 then ()
    else raise Invalid "noise variance must be finite and >= 0"

  (* Squared-exponential (RBF) kernel with length-scale l. Only l^2 matters, and
     l = 0 is the limit: 1 where the points coincide, 0 elsewhere. *)
  fun rbf l =
    (checkLength (not (Real.isNan l));
     fn x => fn x' =>
       if Real.== (l, 0.0) andalso Real.== (x, x') then 1.0
       else Math.exp (~0.5 * Math.pow ((x - x') / l, 2.0)))

  (* Matern 3/2 kernel with length-scale l. *)
  fun matern32 l =
    (checkLength (l > 0.0);
     fn x => fn x' =>
       let val r = Real.abs (x - x')
           val s = Math.sqrt 3.0 * r / l
       in (1.0 + s) * Math.exp (~s) end)

  (* Tiny diagonal jitter for the legacy noise-free predict. *)
  val jitter = 1.0E~9

  (* Double-precision unit of rounding, 2^-52. *)
  val macheps = 1.0 / 4503599627370496.0

  (* Lower-triangular Cholesky factor of (K + noise*I) for the training inputs
     under kernel k, row-major in an n x n array. A pivot counts as zero relative
     to the diagonal entry it was reduced from, which bounds its rounding error,
     so neither the amplitude of the kernel nor a prior variance that differs
     widely between the points matters.
     (Matrix.cholesky and Matrix.solve use an absolute tolerance.) *)
  fun factor (k : kernel) noise (xv : real vector) =
    let
      val n = Vector.length xv
      val a = Array.array (n * n, 0.0)
      fun get (i, j) = Array.sub (a, i * n + j)
      fun set (i, j, x) = Array.update (a, i * n + j, x)
      fun from (i, stop) f = if i >= stop then () else (f i; from (i + 1, stop) f)
      val () = from (0, n) (fn i => from (0, i + 1) (fn j =>
                 set (i, j, k (Vector.sub (xv, i)) (Vector.sub (xv, j))
                            + (if i = j then noise else 0.0))))
      val relTol = real n * macheps
      (* a_ij - sum_{c < j} l_ic l_jc *)
      fun reduced (i, j) =
        let fun go (c, s) = if c >= j then s
                            else go (c + 1, s - get (i, c) * get (j, c))
        in go (0, get (i, j)) end
      val () = from (0, n) (fn j =>
        let
          val d = reduced (j, j)
          (* written so that a NaN pivot is rejected too *)
          val () = if d > relTol * get (j, j) then () else raise NotPositiveDefinite
          val ljj = Math.sqrt d
        in
          set (j, j, ljj);
          from (j + 1, n) (fn i => set (i, j, reduced (i, j) / ljj))
        end)
    in { n = n, l = a } end

  (* Solve L v = b. *)
  fun solveLower { n, l } b =
    let
      val v = Array.fromList b
      fun go i =
        if i >= n then v
        else
          let
            fun acc (j, s) =
              if j >= i then s
              else acc (j + 1, s - Array.sub (l, i * n + j) * Array.sub (v, j))
          in
            Array.update (v, i, acc (0, Array.sub (v, i)) / Array.sub (l, i * n + i));
            go (i + 1)
          end
    in go 0 end

  (* Solve L^T x = v, overwriting v. *)
  fun solveUpper { n, l } v =
    let
      fun go i =
        if i < 0 then v
        else
          let
            fun acc (j, s) =
              if j >= n then s
              else acc (j + 1, s - Array.sub (l, j * n + i) * Array.sub (v, j))
          in
            Array.update (v, i, acc (i + 1, Array.sub (v, i)) / Array.sub (l, i * n + i));
            go (i - 1)
          end
    in go (n - 1) end

  fun normSq v = Array.foldl (fn (x, s) => s + x * x) 0.0 v

  fun checkTargets (n, ys) =
    if List.length ys = n then ()
    else raise Matrix.Dim ("solve: rhs length " ^ Int.toString (List.length ys)
                           ^ " <> matrix size " ^ Int.toString n)

  (* Factor the training covariance and solve for alpha = (K + noise*I)^-1 y.
     Returns the factor, alpha, and the kernel vector and mean at a query. *)
  fun condition (k : kernel) noise xs ys =
    let
      val xv = Vector.fromList xs
      val n = Vector.length xv
      val () = checkTargets (n, ys)
      val fac = factor k noise xv
      val alpha = solveUpper fac (solveLower fac ys)
      fun kstar xq = List.tabulate (n, fn i => k xq (Vector.sub (xv, i)))
      fun mean ks =
        #2 (List.foldl (fn (c, (i, s)) => (i + 1, s + Array.sub (alpha, i) * c))
                       (0, 0.0) ks)
    in { fac = fac, kstar = kstar, mean = mean } end

  fun predict xs ys query l =
    let
      val k = rbf l
    in
      if List.null xs then List.map (fn _ => 0.0) query
      else
        let val { kstar, mean, ... } = condition k jitter xs ys
        in List.map (mean o kstar) query end
    end

  fun predictVar (k : kernel) noise xs ys query =
    let
      val () = checkNoise noise
    in
      if List.null xs then List.map (fn xq => { mean = 0.0, var = k xq xq }) query
      else
        let
          val { fac, kstar, mean } = condition k noise xs ys
          fun at xq =
            let
              val ks = kstar xq
              (* k_*^T (L L^T)^-1 k_* = |L^-1 k_*|^2; rounding can still push the
                 difference a little below 0 *)
              val var = k xq xq - normSq (solveLower fac ks)
            in { mean = mean ks, var = if var < 0.0 then 0.0 else var } end
        in List.map at query end
    end

  fun logMarginalLikelihood (k : kernel) noise xs ys =
    let
      val () = checkNoise noise
      val n = List.length xs
    in
      if n = 0 then 0.0
      else
        let
          val () = checkTargets (n, ys)
          val fac = factor k noise (Vector.fromList xs)
          val quad = normSq (solveLower fac ys)   (* y^T (K+sI)^-1 y *)
          (* log|K| = 2 * sum log L_ii *)
          fun sumLogDiag (i, acc) =
            if i >= n then acc
            else sumLogDiag (i + 1, acc + Math.ln (Array.sub (#l fac, i * n + i)))
          val logDet = 2.0 * sumLogDiag (0, 0.0)
        in
          ~0.5 * quad - 0.5 * logDet - 0.5 * real n * Math.ln (2.0 * Math.pi)
        end
    end
end
