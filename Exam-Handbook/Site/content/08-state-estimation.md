---
title: State estimation — histogram, Gaussian, Kalman and particle filters
nav_title: "08 · State estimation (Kalman)"
section: Topics
decks: [w07]
order: 8
summary: "Week 7. Keeping a belief about where something is, updating it when you sense (Bayes) and when it moves (prediction). Histogram filter on a grid, the 1D Gaussian filter, the matrix Kalman filter, missing measurements, EKF/UKF, particle filters. Every symbol and a tiny worked example for each."
keywords: "week 7 state estimation histogram filter kalman filter bayes prior posterior likelihood evidence predict update sense move gaussian variance covariance innovation gain F H Q R P occlusion missing measurement nan EKF UKF particle filter resampling KalmanNet localization tracking"
---

::: tip How to use this page
Start with **[At a glance](#at-a-glance)**. For a numerical question jump straight to **[Which recipe?](#which-recipe-for-which-question)**. Hover the dotted teal words for definitions. Every formula has a table explaining every symbol, and every idea has a **Tiny worked example** box with numbers small enough to check by hand.
:::

## At a glance

A [[state estimation]] filter keeps a **[[belief]]**: a probability distribution over the [[state]] (for example position, or position and velocity). It repeats two steps forever (slide 9):

1. **Sense = [[measurement update]].** A measurement arrives. Multiply the belief by how likely that measurement is in each state ([[Bayes' rule]]), then normalise. **Uncertainty shrinks.**
2. **Move = [[prediction]].** The object moves. Shift the belief by the motion and spread it by the motion's uncertainty ([[law of total probability]]). **Uncertainty grows.**

The filters differ only in **how the belief is stored**:

| Filter | State | Belief stored as | Can it hold two separate guesses? | Course slides |
|---|---|---|---|---|
| [[Histogram filter]] | discrete grid of cells | one probability per cell | **yes** (multimodal) | 5–13 |
| [[Kalman filter]] (and 1D Gaussian filter) | continuous | one [[Gaussian]]: mean + (co)variance | **no** (unimodal) | 15–30 |
| [[EKF]] / [[UKF]] | continuous, nonlinear models | one Gaussian | no | 31 |
| [[Particle filter]] | continuous | many weighted samples | **yes** | 32 |

![The Kalman version of the cycle. If there is no measurement at a time step, you only predict.](diagram:se_kf_cycle.png)

![Slide 9: localization is a sense/move cycle.](slide:w07/9)

![Slide 4: discrete vs continuous state, multimodal vs unimodal belief, the two axes that pick the filter.](slide:w07/4)

---

## Basic vocabulary

::: term State estimation
Choosing a **state vector** for the quantities you need, then estimating that state **over time** from sensor measurements plus a motion model, and **reporting the uncertainty** alongside each estimate (slide 2). Used for localization, tracking, prediction and sensor fusion.
:::

::: term State | state vector
The quantities you want to know, collected in one vector, e.g. $x = [\text{position}, \text{velocity}]^\top$ or $[x, \dot x, y, \dot y]^\top$. Some components are measured directly (position), others are only **inferred over time** (velocity).
:::

::: term Belief | bel
The filter's current probability distribution over the state: "where do I think it is, and how sure am I". In a histogram filter it is a list of probabilities (one per cell); in a Kalman filter it is a mean vector plus a covariance matrix.
:::

::: term Localization
Estimating where a robot is in a known map from its own sensing and motion. The slides' example: a robot in a row of 5 coloured cells (or doors along a corridor).
:::

::: term Tracking
Estimating the state of a moving object (a car, a ball) over time from repeated detections, usually with a motion model such as constant velocity.
:::

::: term Sensor fusion
Combining several measurements (different sensors, or one sensor over time) into one estimate that is better than any single one, weighting each by how reliable it is. The Kalman update is exactly this weighting.
:::

---

## Probability you need (with tiny examples)

::: term Probability mass | probability (discrete)
For a discrete state (cells), each cell $x_i$ gets a probability $0 \le p(x_i) \le 1$ and they **sum to 1**: $\sum_i p(x_i) = 1$ (slide 10).
:::

::: term Probability density | density | pdf
For a continuous state (position as a real number), the belief is a curve $p(x)$. Probability is the **area** under the curve, and the total area is 1. The height itself is not a probability and **can be larger than 1** for a very narrow curve (slide 17).
:::

![Slide 17: a histogram stores mass per cell; a Gaussian is a density whose total area is 1.](slide:w07/17)

::: term Prior
The belief **before** the current measurement is used: $p(x)$. At the very start, with no information, use a **uniform** prior (every cell equally likely: $1/5$ each for 5 cells, slide 6).
:::

::: term Likelihood | measurement likelihood | measurement model | sensor model
$p(z \mid x)$: the probability of getting **this** measurement $z$ **if** the state were $x$. It describes the sensor. Slide 7: $P(\text{red} \mid \text{red cell}) = 0.6$, $P(\text{red} \mid \text{green cell}) = 0.2$. It is **not** a distribution over $x$, and it need not sum to 1 over the cells.
:::

::: term Posterior | posterior belief
The belief **after** using the measurement: $p(x \mid z)$. It becomes the prior for the next step.
:::

::: term Evidence | normalizer | normaliser | p(z)
$p(z) = \sum_i p(z \mid x_i)\,p(x_i)$: the total probability of the measurement, summed over every cell. Dividing by it makes the posterior sum to 1 (slide 11).
:::

::: term Bayes' rule | Bayes rule | bayes
$$p(x \mid z) = \frac{p(z \mid x)\,p(x)}{p(z)}$$
Posterior = likelihood × prior / evidence. **Posterior ∝ prior × measurement likelihood** (slide 11). This is the measurement update.
:::

::: vars Every symbol in Bayes' rule (slide 11)
| Symbol | Name | Meaning in the robot example |
|---|---|---|
| $x_i$ | state | "the robot is in cell $i$" |
| $z$ | measurement | "the sensor says red" |
| $p(x_i)$ | prior | probability of cell $i$ before sensing |
| $p(z \mid x_i)$ | likelihood | 0.6 if cell $i$ is red, 0.2 if green |
| $p(z)$ | evidence | $\sum_i p(z\mid x_i)p(x_i)$, a single number |
| $p(x_i \mid z)$ | posterior | probability of cell $i$ after sensing |
:::

::: term Law of total probability | total probability
$p(A) = \sum_n p(A \mid B_n)\,p(B_n)$. For motion: the probability of being in cell $j$ after moving is the sum, over every previous cell $i$, of "was in $i$" × "moving from $i$ lands in $j$" (slide 12). This is the prediction step, and on a grid it is a **[[convolution]]**.
:::

![Slide 11: measurement update = Bayes' rule.](slide:w07/11)

![Slide 12: motion update = total probability.](slide:w07/12)

::: term Unimodal | multimodal
**Unimodal**: the belief has one peak (one best guess), like a single Gaussian. **Multimodal**: several separate peaks ("either at door 1 or at door 2"). Histogram and particle filters can be multimodal; a Kalman filter cannot.
:::

![Repeated doors (slide 5): the true belief has two peaks. One Gaussian puts its mean in between, where the robot certainly is not.](diagram:se_modality.png)

---

## Histogram filter (discrete Bayes filter)

::: term Histogram filter | discrete Bayes filter | grid filter | histogram
The Bayes filter for a **discrete** state: the world is a grid of cells and the belief is one probability per cell. **Sense:** multiply by the likelihood, normalise. **Move:** shift and spread by the motion uncertainty (convolution). It can represent any shape (multimodal), but the number of cells explodes with dimension: $m$ bins per dimension and $d$ dimensions give $m^d$ cells (slide 13).
:::

![Slide 6: five cells, uniform prior 0.2 each.](slide:w07/6)

### Sense (measurement update)

::: term Measurement update | sense | update step | correction
Using a new measurement to correct the belief. Histogram: posterior = prior × likelihood, then normalise. Kalman: $x = x^- + K(z - Hx^-)$, $P = (I-KH)P^-$. It always **reduces** uncertainty (or leaves it unchanged).
:::

![Slide 7: the lecture's sensing example. The unnormalised weights sum to 0.36.](slide:w07/7)

![The same computation, step by step.](diagram:se_hist_sense.png)

::: example Tiny worked example: sense "red" (slide 7)
World `[green, red, red, green, green]`, prior `[0.2, 0.2, 0.2, 0.2, 0.2]`, sensor: $P(\text{red}\mid\text{red})=0.6$, $P(\text{red}\mid\text{green})=0.2$.

1. Likelihood of "red" per cell: `[0.2, 0.6, 0.6, 0.2, 0.2]`.
2. Prior × likelihood: `[0.04, 0.12, 0.12, 0.04, 0.04]`.
3. Evidence = sum = **0.36**.
4. Divide by 0.36: `[0.111, 0.333, 0.333, 0.111, 0.111]` = $[\tfrac19, \tfrac13, \tfrac13, \tfrac19, \tfrac19]$. It sums to 1.
:::

::: trap Do not forget to normalise
`[0.04, 0.12, 0.12, 0.04, 0.04]` is **not** a probability distribution (its sum is 0.36). Slide 7 asks exactly "What is missing?": the normalisation.
:::

### Move (prediction)

::: term Prediction | predict step | motion update | move
Advancing the belief through the motion model to the next time step. Histogram: shift by the commanded motion and spread by its uncertainty. Gaussian: means add, variances add. Kalman: $x^- = Fx + u$, $P^- = FPF^\top + Q$. It always **increases** uncertainty (or leaves it unchanged if the motion is exact).
:::

::: term Convolution | convolve
Here: each cell's probability is spread to its neighbours according to the motion kernel and the contributions are added up. With kernel `[0.1, 0.8, 0.1]`, "80% land where intended, 10% one short, 10% one too far". The instructor solution does `np.roll(p, U)` (exact shift) followed by `ndimage.convolve1d(q, [0.1, 0.8, 0.1], mode='wrap')` (spread, wrapping around).
:::

::: term Cyclic world | circular map | wrap around
The last cell is next to the first (slide 8: "the last cell wraps to the first"). In code: `np.roll` and `mode='wrap'`. With walls instead, probability cannot wrap.
:::

![Slide 8: a known shift transports the belief unchanged; uncertain motion spreads it.](slide:w07/8)

![Exact move = shift. Uncertain move = shift + spread. Many moves with no sensing → uniform: all information lost.](diagram:se_hist_move.png)

::: example Tiny worked example: move U = +1 with kernel [0.1, 0.8, 0.1]
Belief `[0, 1, 0, 0, 0]` (certainly in cell 2).
1. Exact shift by 1: `[0, 0, 1, 0, 0]`.
2. Spread: 0.8 stays in cell 3, 0.1 goes to cell 2 (undershoot), 0.1 to cell 4 (overshoot) → `[0, 0.1, 0.8, 0.1, 0]`.

Total probability is still 1. Moving never needs normalising (unless probability fell off a wall).
:::

::: exam Facts about the histogram filter
- Sensing = Bayes rule (multiply, normalise) → information **gained**. Moving = total probability / convolution → information **lost**.
- "Measurement involves Bayes rule and movement involves convolution" → **true**. The swapped version ("measurement involves convolution, movement involves Bayes") → **false**.
- Histogram filter: **discrete** states, **multimodal** beliefs (TRUE). "Histogram filter concerns unimodal distributions" → **FALSE**.
- Moving many times without sensing → the belief tends to **uniform**.
- Cost $m^d$: fine in 1–2D, hopeless in high dimensions.
:::

@@recipe histogram_filter.py

---

## The Gaussian (1D) filter

### The Gaussian

::: term Gaussian | normal distribution | gaussian distribution
The bell curve
$$p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$
fully described by two numbers: the **[[mean]]** $\mu$ (where the peak is) and the **[[variance]]** $\sigma^2$ (how wide it is). It is symmetric with one peak. The Kalman filter keeps the belief as exactly one Gaussian.
:::

::: term Mean | mu | μ
The centre of the distribution, i.e. the best single estimate. For a vector state it is a mean **vector**.
:::

::: term Variance | σ² | sigma squared
The spread of the distribution, $\sigma^2$, in **squared** units (m²). A small variance means a narrow, confident belief. Every formula on the slides uses **variances**: if a question gives a **standard deviation** $\sigma$, square it first.
:::

::: term Standard deviation | std | σ
$\sigma = \sqrt{\text{variance}}$, in the same units as the state. About 68% of a Gaussian lies within $\mu \pm \sigma$ and 95% within $\mu \pm 2\sigma$.
:::

![Slide 18: which curves are Gaussian (single, symmetric bell) and which has the smallest variance (the narrowest)? A narrow estimate is only trustworthy if the model and noise assumptions are right.](slide:w07/18)

### Gaussian measurement update (slides 19–21)

::: vars Every symbol in the 1D update (slide 20)
$$\mu' = \frac{r^2\,\mu + \sigma^2\,\nu}{\sigma^2 + r^2} \qquad \sigma'^2 = \frac{\sigma^2\, r^2}{\sigma^2 + r^2}$$
| Symbol | Meaning |
|---|---|
| $\mu, \sigma^2$ | prior mean and variance (belief before the measurement) |
| $\nu, r^2$ | the measurement value and its variance (sensor noise) |
| $\mu', \sigma'^2$ | posterior mean and variance |

Each mean is weighted by the **other** one's variance, so the more certain input wins. $\sigma'^2 = 1/(1/\sigma^2 + 1/r^2)$ is always **smaller than both** inputs.
:::

::: tip Same thing written with the Kalman gain
$K = \frac{\sigma^2}{\sigma^2 + r^2}$, $\;\mu' = \mu + K(\nu - \mu)$, $\;\sigma'^2 = (1-K)\sigma^2$. $K$ = how much of the gap between measurement and prediction you accept. $K \to 1$: trust the measurement. $K \to 0$: ignore it.
:::

![Slide 20: the posterior is narrower than either input.](slide:w07/20)

![Three updates. Right: when prior and measurement strongly disagree, the formula still gives a narrow posterior in a place neither believed. That is a sign the model or noise values are wrong.](diagram:se_gauss_update.png)

::: example Tiny worked examples (slide 21, checked)
- **Equal uncertainty:** prior $(\mu=10, \sigma^2=4)$, measurement $(\nu=12, r^2=4)$ → $\mu' = (4\cdot10 + 4\cdot12)/8 = \mathbf{11}$, $\sigma'^2 = 16/8 = \mathbf{2}$. Halfway, and half the variance.
- **More precise measurement:** prior $(10, 8)$, measurement $(13, 2)$ → $\mu' = (2\cdot10 + 8\cdot13)/10 = \mathbf{12.4}$, $\sigma'^2 = 16/10 = \mathbf{1.6}$. Pulled toward 13.
- **Gain form:** $x^-=10$, $P^-=4$, $z=14$, $R=12$ → $K = 4/16 = 0.25$, $x = 10 + 0.25\cdot4 = \mathbf{11}$, $P = 0.75\cdot4 = \mathbf{3}$.
:::

### Gaussian prediction (slide 22)

::: vars Every symbol in the 1D prediction
$$\mu' = \mu + u \qquad \sigma'^2 = \sigma^2 + q^2$$
| Symbol | Meaning |
|---|---|
| $u$ (slides: $\nu$) | the commanded / expected displacement |
| $q^2$ (slides: $r^2$, code: `motion_sigma`, Q) | variance of the displacement (how inexact the motion is) |
:::

![Means add and variances add.](diagram:se_gauss_predict.png)

::: example Tiny worked example (slide 22)
Belief $(\mu=8, \sigma^2=4)$, move $+10$ with variance 6 → $(8+10,\; 4+6) = (\mathbf{18}, \mathbf{10})$.
:::

### The full 1D filter (slide 23 exercise)

Start $\mu = 0$, $\sigma^2 = 10000$ (we know nothing). Measurements `[5, 6, 7, 9, 10]` with $R=4$; after each, move `[1, 1, 2, 1, 1]` with $Q=2$. **Update, then predict.**

| step | z | after update (mean, var) | after predict (mean, var) |
|---|---|---|---|
| 1 | 5 | 4.998, 3.998 | 5.998, 5.998 |
| 2 | 6 | 5.999, 2.400 | 6.999, 4.400 |
| 3 | 7 | 7.000, 2.095 | 9.000, 4.095 |
| 4 | 9 | 9.000, 2.024 | 10.000, 4.024 |
| 5 | 10 | 10.000, 2.006 | **11.000, 4.006** |

Notice: the huge initial variance means the first measurement is trusted almost completely (K ≈ 1). The variance then settles at a steady level.

@@recipe kalman_1d.py

---

## The Kalman filter (vectors and matrices)

### Why a vector state? Position tells you velocity

![Slide 16: for a human, guessing the next point (A, B or C) of a moving object is easy. A machine needs a motion model: that is what the Kalman filter adds.](slide:w07/16)

![Slide 25: a tracked object. Where should it be at t = 3? A model with velocity can predict that.](slide:w07/25)

![Slide 27: position observations at t = 1, 2, 3: from these alone the velocity can be inferred.](slide:w07/27)

::: term Covariance matrix | covariance
For a vector state, the uncertainty is a matrix. The **diagonal** holds each component's variance (e.g. $P_{00}$ = position variance, $P_{11}$ = velocity variance). The **off-diagonal** entries are covariances: how errors in two components move together. A positive $P_{01}$ means "if the position is actually bigger than estimated, the velocity probably is too". It is symmetric, and drawn as an ellipse (slide 26).
:::

::: term Multivariate Gaussian
A Gaussian over a vector: mean vector $\mu$ and covariance matrix $\Sigma$,
$p(x) = \frac{\exp\left(-\frac12 (x-\mu)^\top \Sigma^{-1}(x-\mu)\right)}{\sqrt{(2\pi)^k|\Sigma|}}$, with $k$ the state dimension. Its contour lines are ellipses (slide 26).
:::

![Slide 26: mean vector, covariance matrix, and the ellipses they describe.](slide:w07/26)

![Slide 28: position measured, velocity inferred. The prior ellipse is tilted by the motion model; intersecting it with the measurement pins down the velocity.](slide:w07/28)

::: exam A position-only sensor still corrects the velocity
State $x = [p, v]^\top$, sensor measures position only: $H = [1\ 0]$. The velocity column of $H$ is zero, **but** the gain is
$$K = PH^\top S^{-1} = \frac{1}{P_{pp} + R}\begin{bmatrix}P_{pp}\\ P_{vp}\end{bmatrix}$$
so the velocity gets the correction $K_v\,y = \frac{P_{vp}}{P_{pp} + R}\,y$ (with innovation $y = z - p^-$). Whenever the **position–velocity cross-covariance $P_{vp} \ne 0$** (the prediction step creates it: $P^- = FPF^\top + Q$ with $F = \begin{bmatrix}1 & \Delta t\\0 & 1\end{bmatrix}$ couples them) and the innovation is non-zero, **both** the position **and** the velocity means change. Velocity is never measured, yet it becomes known over time.
:::

::: example Tiny worked example: velocity corrected by a position measurement
$P^- = \begin{bmatrix}4 & 2\\2 & 3\end{bmatrix}$, $R = 4$, predicted position 10, measured 12 → $y = 2$, $S = 4 + 4 = 8$.
$K = [4/8,\ 2/8] = [0.5,\ 0.25]$. Position $+0.5\cdot2 = +1.0$; velocity $+0.25\cdot2 = +0.5$. If $P_{vp}$ were 0, the velocity would not change.
:::

![The same idea computed. Left: velocity unknown. Middle: after prediction, fast velocities predict far positions, so the ellipse tilts. Right: measuring only the position now also tells us the velocity.](diagram:se_pos_vel.png)

![Slide 29: the position–velocity state model. Position is measured directly, velocity is inferred. F = [[1, 1], [0, 1]] advances the state; H = [1, 0] picks out the measured position.](slide:w07/29)

### The equations (slide 30)

::: tip Matrix Kalman calculator (no Python needed)
[Calculators → Matrix Kalman filter](calculators.html#c-kf) takes any x, P, F, Q, H, R, u and a list of measurements (2D, 4D, any size; `nan` = missing) and prints **every intermediate matrix** of every step: F·x, P⁻, S, S⁻¹, K, y, the new x and P. Use it to check a hand calculation, or when the question gives the matrices directly.
:::

![Slide 30: Kalman prediction and measurement update, with the lecture's names.](slide:w07/30)

::: steps The Kalman filter
**Predict:**
$$x^- = F\,x + u \qquad P^- = F\,P\,F^\top + Q$$
**Update** (only if a measurement $z$ exists):
$$y = z - H\,x^- \qquad S = H\,P^-\,H^\top + R \qquad K = P^-\,H^\top\,S^{-1}$$
$$x = x^- + K\,y \qquad P = (I - K\,H)\,P^-$$
:::

::: vars Every symbol in the Kalman filter (n = state size, m = measurement size)
| Symbol | Name (slide 30) | Shape | Meaning |
|---|---|---|---|
| $x$ | state mean | n | current best estimate, e.g. $[p, v]$ |
| $P$ | state covariance | n×n | uncertainty of $x$ |
| $F$ | state transition matrix | n×n | how the state evolves in one step without noise ("the motion model") |
| $u$ | known state increment = $B\times$control | n | known push, e.g. commanded acceleration; 0 if none |
| $Q$ | process noise covariance | n×n | covariance of **unmodelled motion**: how wrong $F$ may be per step |
| $x^-, P^-$ | predicted (prior) mean, covariance | n, n×n | belief after predicting, before using $z$ |
| $z$ | measurement vector | m | what the sensor reported |
| $H$ | measurement matrix | m×n | maps a state to the measurement it would produce |
| $R$ | measurement noise covariance | m×m | sensor noise (**variances**) |
| $y$ | innovation | m | measurement minus predicted measurement: the "surprise" |
| $S$ | innovation covariance | m×m | expected spread of $y$ (prediction uncertainty + sensor noise) |
| $K$ | Kalman gain | n×m | how much each state component moves per unit of surprise |
| $I$ | identity matrix | n×n | |
:::

::: term Kalman filter | KF
The Bayes filter when the belief is one Gaussian, the motion and measurement models are **linear** ($F$, $H$), and the noises are independent Gaussians ($Q$, $R$). Under exactly those conditions its posterior is **exact** (slide 15). Predict: $x^- = Fx + u$, $P^- = FPF^\top + Q$. Update: $K = P^-H^\top(HP^-H^\top+R)^{-1}$, $x = x^- + K(z - Hx^-)$, $P = (I-KH)P^-$.
:::

::: term State transition matrix | F | transition matrix
The matrix $F$ in $x^- = Fx$: the motion model. Constant velocity in 1D: $F = \begin{bmatrix}1 & \Delta t\\0 & 1\end{bmatrix}$ ("new position = position + velocity·Δt; velocity unchanged").
:::

::: term Measurement matrix | H | observation matrix
The matrix $H$ that turns a state into the measurement it would produce: $z_{\text{expected}} = Hx$. Measuring the position of $[p, v]$: $H = [1\;\;0]$.
:::

::: term Process noise | Q | process noise covariance
$Q$: how much the real motion can deviate from the model $F$ in one step (unmodelled accelerations, bumps). Larger $Q$ → the filter trusts its model less and measurements more.
:::

::: term Measurement noise | R | measurement noise covariance | observation noise
$R$: the sensor's noise covariance (variances on the diagonal). Larger $R$ → measurements are trusted less and the estimate gets smoother but slower.
:::

::: term Innovation | residual | y
$y = z - Hx^-$: how far the actual measurement is from what the prediction said it would be.
:::

::: term Innovation covariance | S
$S = HP^-H^\top + R$: how big the innovation is expected to be, i.e. prediction uncertainty mapped into measurement space plus sensor noise.
:::

::: term Kalman gain | K | gain
$K = P^-H^\top S^{-1}$: the weighting between prediction and measurement. Big $P^-$ (unsure prediction) or small $R$ (good sensor) → big $K$ → follow the measurement. In 1D, $K = P^-/(P^-+R)$, between 0 and 1.
:::

::: example Tiny worked example by hand (2D state, numbers you can check)
State $[p, v]$. Start $x = [0, 1]$, $P = I$, $F = \begin{bmatrix}1&1\\0&1\end{bmatrix}$, $Q = 0$, $H = [1\;0]$, $R = 1$, measurement $z = 2$.

1. **Predict:** $x^- = [0+1,\; 1] = [1, 1]$. $P^- = FPF^\top = \begin{bmatrix}2&1\\1&1\end{bmatrix}$. (Position got less certain, and position and velocity are now correlated.)
2. **Innovation:** $y = 2 - 1 = 1$.
3. $S = P^-_{00} + R = 2 + 1 = 3$.
4. $K = P^-H^\top/S = [2, 1]/3 = [0.667, 0.333]$.
5. $x = [1 + 0.667\cdot1,\; 1 + 0.333\cdot1] = [\mathbf{1.667}, \mathbf{1.333}]$. **The velocity changed even though only the position was measured**, through the off-diagonal 1 in $P^-$.
6. $P = (I - KH)P^- = \begin{bmatrix}0.667&0.333\\0.333&0.667\end{bmatrix}$.
:::

### Building F, H and Q for common models

| Model | State | $F$ | $H$ (measure position) |
|---|---|---|---|
| 1D constant velocity | $[p, v]$ | $\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}$ | $[1\;0]$ |
| 2D constant velocity, order $[x, \dot x, y, \dot y]$ | 4 | $\begin{bmatrix}1&\Delta t&0&0\\0&1&0&0\\0&0&1&\Delta t\\0&0&0&1\end{bmatrix}$ | $\begin{bmatrix}1&0&0&0\\0&0&1&0\end{bmatrix}$ |
| 2D constant velocity, order $[x, y, \dot x, \dot y]$ | 4 | $\begin{bmatrix}1&0&\Delta t&0\\0&1&0&\Delta t\\0&0&1&0\\0&0&0&1\end{bmatrix}$ | $\begin{bmatrix}1&0&0&0\\0&1&0&0\end{bmatrix}$ |
| 1D constant acceleration | $[p, v, a]$ | $\begin{bmatrix}1&\Delta t&\tfrac12\Delta t^2\\0&1&\Delta t\\0&0&1\end{bmatrix}$ | $[1\;0\;0]$ |

::: trap State order decides F and H
Read how the question orders the state ($[x, \dot x, y, \dot y]$ vs $[x, y, \dot x, \dot y]$) and build $F$ and $H$ to match. A wrong order still "runs" and gives a wrong answer.
:::

::: tip Q and R in the questions
"No process noise" → $Q = 0$. "No external forces" → $u = 0$. A measurement **standard deviation** of 0.3 → $R = 0.09$. Matrices printed in the question are used **exactly as printed**, even if they look odd (e.g. not symmetric).
:::

### One step at a time

Same numbers without code: the [matrix Kalman calculator](calculators.html#c-kf).

@@recipe kalman_single_steps.py

---

## Missing measurements, occlusion and order of steps

::: term Missing measurement | missed detection | no measurement
A time step where the sensor gives nothing (object hidden, detector failed, `nan` in the data). **Correct handling: predict as usual and skip the update.** The estimate coasts along the motion model and $P$ grows each step. When a measurement returns, update normally; the large $P$ makes the gain large, so the filter snaps back quickly.
:::

![During the gap the estimate coasts at constant velocity and the uncertainty band widens. The first measurement after the gap pulls it back hard.](diagram:se_missing.png)

::: trap Three wrong ways to handle a missing measurement
- **Substituting z = 0** with the usual R: drags the estimate toward 0.
- **Freezing** mean and covariance: the object keeps moving and the uncertainty must grow.
- **Using the predicted position as a fake measurement:** shrinks P with information you don't have (over-confidence).

Correct: **predict every frame, skip the correction while missing, correct when a valid measurement arrives.**
:::

::: trap Updating with nan poisons everything
In code, `z - H @ x` with `z = nan` makes the whole state `nan` forever. Check `np.isnan(z)` and `continue` before the update.
:::

::: trap Which comes first, predict or update?
Read the question's wording:
- The given $x_0, P_0$ is the belief **at** time 0, and there is a measurement **at** time 0 → **update** first (no predict), then for each later time step predict, then update if a measurement exists.
- "Predicted state … then measured" → only an update.
- Slide 23 and the instructor code: update, then predict, per measurement.
- "Immediately after consuming the last row" → stop after that row's update (or after its predict, if it had no measurement). Do **not** predict once more.
:::

::: example Tiny worked example: one missing step
$x = [5, 1]$, $P = \operatorname{diag}(0.1, 0.1)$, $F = \begin{bmatrix}1&1\\0&1\end{bmatrix}$, $Q = \operatorname{diag}(0.01, 0.01)$, and the next measurement is `nan`.
Predict only: $x^- = [6, 1]$, $P^- = \begin{bmatrix}0.1+0.1+0.01 & 0.1\\0.1 & 0.11\end{bmatrix} = \begin{bmatrix}0.21&0.1\\0.1&0.11\end{bmatrix}$. No update. Report $x = [6, 1]$ with that larger $P$.
:::

@@recipe kalman_filter.py

---

## Tuning: Q versus R

![Large Q / small R: follows the measurements (noisy, quick). Small Q / large R: follows the model (smooth, lags behind real changes).](diagram:se_q_vs_r.png)

| Increase… | Filter believes… | Estimate becomes… |
|---|---|---|
| $Q$ (process noise) | the motion model is unreliable | responsive, noisier, trusts measurements |
| $R$ (measurement noise) | the sensor is unreliable | smooth, slower, lags at manoeuvres |
| initial $P$ | the initial guess is unreliable | first measurements dominate (K ≈ 1) |

::: exam True or false: variance and belief shape
- *"In Kalman filter, the variance of the estimation is higher after measurement"* → **FALSE** (measurement reduces it).
- *"… higher after movement"* → **TRUE** (prediction adds $Q$ and spreads).
- *"Kalman filter concerns discrete states"* → **FALSE** (continuous). *"… unimodal distributions"* → **TRUE**. *"… multimodal"* → **FALSE**.
:::

---

## Nonlinear models: EKF and UKF (slide 31)

::: term EKF | extended Kalman filter
A Kalman filter for **nonlinear** motion $f(x)$ or measurement $h(x)$ models. Propagate the mean through the real nonlinear functions, and propagate the covariance with their **local [[Jacobian|Jacobians]]** (a linearisation at the current estimate) in place of $F$ and $H$. Still one Gaussian. Example: radar measures range and bearing, while the state is Cartesian position and velocity.
:::

::: term Jacobian
The matrix of first partial derivatives of a vector function: entry $(i, j) = \partial f_i / \partial x_j$. It is the best linear approximation of $f$ near a point, and the EKF uses it in place of $F$ and $H$.
:::

::: term UKF | unscented Kalman filter | sigma points
A Kalman filter for nonlinear models that skips derivatives. It picks a small set of deterministic **sigma points** around the mean (spread according to the covariance), pushes each through the nonlinear $f$ or $h$, and computes the new mean and covariance from the transformed points. Still one Gaussian; usually more accurate than the EKF for strong nonlinearity.
:::

![Slide 31.](slide:w07/31)

---

## Particle filter (slide 32)

::: term Particle filter | particles | sequential Monte Carlo
Represents the belief by many **weighted samples** (particles), each one a full guess of the state. Each step: (1) move every particle with sampled motion noise, (2) weight each by the measurement likelihood, (3) normalise the weights, (4) **resample** when needed. It handles nonlinear models and **multimodal** beliefs (the repeated doors). It needs enough particles in the plausible regions, and the cost grows with the particle count.
:::

::: term Resampling | resample
Drawing a new set of particles **with replacement** in proportion to their weights: heavy particles get copied, light ones disappear. Without it most weights become ~0 (**degeneracy**) and the computation is wasted on hopeless guesses.
:::

::: term Effective sample size | N_eff | degeneracy
$N_{\text{eff}} = 1/\sum_i w_i^2$ (normalised weights): roughly how many particles are actually contributing. Resample when it drops low.
:::

![The particle filter loop.](diagram:se_particles.png)

![Slide 32.](slide:w07/32)

@@recipe particle_filter.py

---

## KalmanNet (slide 34)

::: term KalmanNet
A learned variant of the Kalman filter (state-estimation guest content). It keeps the Kalman structure (predict → innovation → correction $\hat x^+ = \hat x^- + K(z - h(\hat x^-))$) but a **recurrent neural network (RNN) estimates the gain K** from the filter signals and their history, instead of computing it from the covariance recursion with $F, H, Q, R$. It is useful when the noise statistics are unknown or the model is partly wrong.
:::

![Slide 34: classical Kalman filter vs KalmanNet. Only the way K is obtained differs.](slide:w07/34)

---

## Which recipe for which question?

| The question gives you… | Use |
|---|---|
| Cells, colours, P(hit)/P(miss), moves of U cells | [Histogram filter recipe](#histogram-filter-discrete-bayes-filter) |
| One mean + variance, measurements with a variance, displacements | [1D recipe](#the-full-1d-filter-slide-23-exercise) |
| A current state + covariance, "the next predicted state" | [Single-step recipe](#one-step-at-a-time) (predict part) |
| A predicted state, a measurement, R, "only the update step" | [Single-step recipe](#one-step-at-a-time) (update part) |
| A sequence of measurements, some `nan`, matrices F, H, Q, R | [Sequence recipe](#missing-measurements-occlusion-and-order-of-steps) |
| "Why/what happens when…" (theory) | [Theory checklist](#theory-checklist-read-before-the-exam) |

---

## Theory checklist (read before the exam)

![Slide 33: the lecture's own key ideas. Prediction propagates the belief through a motion model; a measurement update combines likelihood and prior, then normalises; the Kalman filter does both analytically for a linear Gaussian model; a useful estimate needs a defensible model and calibrated uncertainty.](slide:w07/33)

- [ ] State estimation = state vector + estimate over time from sensors + motion model + report uncertainty. Uses: localization, tracking, prediction, sensor fusion.
- [ ] Sense = Bayes (prior × likelihood / evidence) → uncertainty down. Move = total probability (convolution on a grid) → uncertainty up.
- [ ] Histogram filter: discrete, multimodal, cost $m^d$. Normalise after sensing. Many moves without sensing → uniform.
- [ ] Gaussian update: $\mu' = (r^2\mu + \sigma^2\nu)/(\sigma^2+r^2)$, $\sigma'^2 = \sigma^2r^2/(\sigma^2+r^2)$, narrower than both inputs. Predict: means add, variances add.
- [ ] Kalman: one Gaussian, exact for linear models + Gaussian noise. Know F, H, Q, R, y, S, K, P. Position measurements reveal velocity via the covariance.
- [ ] Missing measurement → predict only. Never z = 0, never freeze.
- [ ] Bigger Q → trust measurements; bigger R → trust the model (smoother, lag).
- [ ] EKF = Jacobians; UKF = sigma points; both still one Gaussian.
- [ ] Particle filter: weighted samples, sample motion → weight → normalise → resample. Multimodal OK. Needs enough particles.
- [ ] KalmanNet: an RNN learns the gain K; the rest of the Kalman structure stays.
