# Orsia Inverse design

[User guide](README.md) · [Class relationships](#class-relationships) · [Scientific algorithms](#scientific-algorithms) · [Public API by module](#public-api-by-module)

## Design rationale

Instrument studies and operational retrievals need the same comparison: how much a change in a physical parameter affects the measurements relative to their noise. Orsia Inverse uses the same parameter scales and measurement covariance for both tasks. A study can evaluate sensitivity before observations exist. A retrieval adds observations, an initial state, bounds and optional prior information. Reporting the data rank separately from the rank with priors shows how many independent directions the measurements constrain locally.

The caller selects the rows and supplies a predictor, so the solver can use different forward models without depending on their composition. Predictions, Jacobian rows and both covariance axes must keep the same order throughout a fit. The [README](README.md) follows one predictor from a band comparison to a retrieval.

## Class relationships

### Shared state and separate predictions

A `BlockProblem` assigns measurement blocks to state columns. Each block supplies its own prediction function. Shared column indices make several blocks constrain the same parameter, while the result type distinguishes an estimate from a rejected fit.

Solid arrows point to objects retained through the named fields. Dashed arrows identify inputs and results as labelled.

![BlockProblem groups predictions, state parameters and priors for fit_blocks.](design/blocks.svg)

For a single measurement vector, the dense solver uses the supplied parameter scales and optional prior. A rejection carries the failure reason separately from the numerical diagnostics of an accepted solution.

![State parameters and a prior condition the dense fit. Its result can be a rejection.](design/dense.svg)

## Scientific algorithms

### Local information in scaled coordinates

Let $x$ contain $p$ physical parameters and let $D$ be the diagonal matrix of their positive scales in the same units. For $m$ measurements, the physical Jacobian $J$ has shape $m \times p$. [Whitening](../orsia-foundations/README.md#covariance-and-signed-bias) supplies $B$ such that $BCB^\top=I$ for the fixed centered error covariance $C$. A scaled perturbation $\delta z$ changes the physical state by $D\delta z$ and the whitened prediction to first order by $M\delta z$.

$$
M=BJD,\qquad H_{\mathrm{data}}=M^\top M,\qquad M=U\Sigma V^\top.
$$

[Local information](src/orsia_inverse/information.py) returns the full precision $H_{\mathrm{data}}$ and descending singular values $\sigma_i$ in `float64`. The [rank rule](src/orsia_inverse/numerical_rank.py) selects columns of $V$ without truncating the precision:

$$
K=\{i:\sigma_i>\max(a,b\sigma_1)\},\qquad \operatorname{rank}(M)=|K|,\qquad V_{\mathrm{retained}}=V_{:,K}.
$$

The absolute and relative thresholds default to $a=0$ and $b=\epsilon_{64}\max(m,p)$, where $\epsilon_{64}$ is `float64` machine epsilon. Bounds do not enter this analysis. A zero Jacobian has rank zero. Empty rows, failed whitening or numerical failure give a rejection reason instead of a rank.

### Bounded nonlinear least squares

Write $x=Dz$ in scaled coordinates. For observations $y$, prediction $f(x)$ and an optional prior with reference $x_a$ and precision root $P$, [the dense fit](src/orsia_inverse/fit.py) forms a dimensionless residual $r$, its scaled Jacobian $A$ and cost $F$. Without a prior, it omits the second block of rows.

$$
r(z)=\begin{bmatrix}B(f(x)-y)\\P(x-x_a)\end{bmatrix},\qquad
A(z)=\begin{bmatrix}M(x)\\PD\end{bmatrix},\qquad F(z)=\tfrac12\|r(z)\|_2^2.
$$

The fit rejects empty data, an initial state outside the physical bounds $[l,u]$ or failed whitening before prediction. It starts at $z_0=D^{-1}x_0$ with bounds $[D^{-1}l,D^{-1}u]$. SciPy's trust-region reflective solver can move the start slightly inside a bound. Each evaluation uses $x=\operatorname{clip}(Dz,l,u)$ to guard against roundoff and obtains the prediction and physical Jacobian together.

The solver proposes a feasible step $s$ from the local least-squares model, compares the actual cost reduction $\Delta F=F(z)-F(z+s)$ with the predicted reduction to adjust the trust region, and accepts $z+s$ only if the cost decreases. With gradient, step and cost tolerances $t_g,t_x,t_f$, the stopping tests are:

$$
\|v\odot(A^\top r)\|_\infty<t_g,\qquad
\|s\|_2<t_x(t_x+\|z\|_2),\qquad
\Delta F<t_f F\ \text{ and }\ \rho>1/4.
$$

Here $v_i$ is the distance to the finite bound in the direction of the negative gradient component, or one if there is no such bound. For a positive predicted reduction, $\rho$ is the actual reduction divided by the predicted reduction. Otherwise $\rho$ is one if both reductions vanish and zero in all other cases. Any test can stop the fit.

Exhausting the evaluation budget without convergence or encountering a numerical failure rejects the fit. A predictor returning `None` ends the fit as `initial_unpredictable` on the first call or `trial_unpredictable` thereafter. The failed call counts against the budget.

### Diagnostics at the accepted state

The dense fit returns the physical state, raw residual $f(x)-y$, cost, active bounds and termination details. It applies the rank rule separately to $M$ and $A$ with their respective dimensions. For a full-column-rank $A=U_A\Sigma_A V_A^\top$ with no active bounds, let $U_d$ contain the first $m$ rows of the thin factor $U_A$. The physical Gauss-Newton covariance and observation gain are

$$
L=DV_A\Sigma_A^{-1},\qquad C_{\mathrm{GN}}=LL^\top,\qquad G=LU_d^\top B.
$$

Measurement noise contributes $GCG^\top$, which can differ from $C_{\mathrm{GN}}$ when the prior adds curvature. [Fit tests](tests/test_fit.py) compare both diagnostics with a linear reference. If a bound is active, the augmented rank is deficient or the diagnostic calculation fails, both diagnostics are `None`.

### Sparse fits with shared parameters

[Block fitting](src/orsia_inverse/blocks.py) assumes zero cross-covariance between blocks. For block $j$, let $S_j$ select distinct global coordinates in the declared order. Reusing an index across blocks makes the coordinate common to their predictors. With local observations $y_j$, whitening $B_j$ and local physical Jacobian $J_j$, the block contributes

$$
r_j=B_j(f_j(S_j x)-y_j),\qquad A_j=B_jJ_j S_jD.
$$

The fit prepares all whitening operators before prediction, stacks blocks in input order and appends each selected prior as $P_j(S_jx-x_{a,j})$ with Jacobian $P_j S_jD$ for that prior's selection. Parallel evaluation preserves assembly order and identifies the first block in that order with unavailable whitening or prediction. The budget counts joint evaluations.

`solve_sparse` accepts this assembly or a caller's prepared `float64` residual and compressed sparse row Jacobian. It uses the same stopping tests. The trust-region solver uses LSMR to approximate the Gauss-Newton step for multiple coordinates and an exact solve for a single coordinate. It returns the converged state in solver coordinates, cost, active bounds and termination details. `fit_blocks` converts the state back to physical units. Neither path computes dense rank or uncertainty diagnostics.

### Consolidation of correlated estimates

When $y$ already estimates each coordinate directly, [consolidation](src/orsia_inverse/consolidation.py) balances the correction against a sparse penalty matrix $R$ that gives dimensionless residuals $Rx$. It minimizes the following cost without bounds, using the pseudoinverse $C^+$ on the range of $C$:

$$
F(x)=\tfrac12(x-y)^\top C^+(x-y)+\tfrac12\|Rx\|_2^2,\qquad x-y\in\operatorname{range}(C).
$$

The solver applies conjugate gradients to $Tq=Ry$ on the penalty rows, starting at $q=0$. Each iteration applies $Tq=q+RC(R^\top q)$ by matrix products. The identity term makes $T$ positive definite even for singular $C$. The final dual iterate $q$ determines the state and both costs:

$$
g=R^\top q,\qquad x=y-Cg,\qquad
F_{\mathrm{data}}=\tfrac12g^\top Cg,\qquad F_{\mathrm{penalty}}=\tfrac12\|Rx\|_2^2.
$$

After at most `max_iterations` steps, the solver recomputes the relative residual $\|Rx-q\|_2/\|Ry\|_2$. It accepts a value at or below `relative_tolerance`, including after the last allowed update. If $Ry=0$, the state stays at $y$ with zero iterations and zero relative residual. Solver breakdown, a failed residual check or invalid state or cost raises `numpy.linalg.LinAlgError`. The [consolidation tests](tests/test_consolidation.py) check agreement with dense normal equations and preservation of exact contrasts under singular covariance.

## Public API by module

[State and information](#state-and-information) · [Fits and consolidation](#fits-and-consolidation)

The diagrams follow `__all__` where declared and otherwise show non-private definitions owned by each module. Module names are relative to `orsia_inverse`. Source links precede the diagrams. Cards group fields and properties above operations. Module cards show free functions, constants and type aliases. `Extends` names the public base that supplies inherited members. Explicit constructors appear with the operations. Generated methods are omitted.

Short signatures show parameter names and selected types without generic arguments. `...` abbreviates a parameter list. Use the source links for complete annotations, keyword restrictions and defaults.

### State and information

[`model`](src/orsia_inverse/model.py) · [`information`](src/orsia_inverse/information.py)

![State and information: model, StateParameter, StatePrior, information, LocalInformation.](design/api-state-and-information.svg)

### Fits and consolidation

[`fit`](src/orsia_inverse/fit.py) · [`blocks`](src/orsia_inverse/blocks.py)

![Fits and consolidation: fit, FitSolution, FitRejection, SparseFitSolution, blocks, MeasurementBlock, BlockProblem, BlockFitSolution, BlockFitRejection.](design/api-fits-and-consolidation.svg)

[`consolidation`](src/orsia_inverse/consolidation.py)

![Fits and consolidation: consolidation, ConsolidatedEstimates.](design/api-fits-and-consolidation-2.svg)
