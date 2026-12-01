:::plain
**The flow:** what changes without labels $\to$ clustering as an optimization problem (WCSS) $\to$ k-means: assign, update, converge $\to$ worked example, two full iterations $\to$ limitations and k-means++ $\to$ k-medoids $\to$ kernel k-means $\to$ density-based clustering: DBSCAN $\to$ worked DBSCAN example, three settings $\to$ choosing $\epsilon$ and minPts $\to$ HDBSCAN.
:::

:::add Scope of these notes
These notes cover the unsupervised-learning material studied in this chapter: hard clustering through HDBSCAN, followed by autoencoders (Part 6.2). **Soft clustering is intentionally excluded:** no Gaussian mixture models, EM, or soft-membership derivations are included. The emphasis is on first-principles intuition, the mathematics behind each algorithm, and the solved numerical examples needed for exam preparation.
:::

| | |
|---|---|
| **Clustering:** | k-means, k-means++, k-medoids, kernel k-means, DBSCAN, HDBSCAN |
| **Autoencoders:** | vanilla, linear/PCA, denoising, sparse, variational |
| **Main clustering question:** | how do we discover structure without labels? |
| **Main AE question:** | how do we learn a useful latent representation from the input itself? |

## 6.1.1 Unsupervised Learning: What Changes When Labels Disappear?

In supervised learning we observe pairs

$$(\mathbf x_i, y_i),$$

where $\mathbf x_i$ is the feature vector and $y_i$ is the known target. In unsupervised learning, the target is missing. We only observe

$$\boxed{X = \{\mathbf x_i\}_{i=1}^n, \qquad \mathbf x_i\in\mathbb R^d.}$$

The goal is therefore not to imitate a known label, but to discover structure already present in the data. Typical unsupervised tasks include clustering, dimensionality reduction, density estimation, anomaly detection, and representation learning. In this chapter, the two main themes are:

$$\boxed{\text{clustering: discover groups}} \qquad\text{and}\qquad \boxed{\text{autoencoders: discover representations.}}$$

:::fig raw
:::

:::cap
Left: raw data, no labels are supplied. Right: a clustering algorithm discovers groups.
:::

### Hard clustering

For $k$ clusters, hard clustering produces a partition

$$C_1, \dots, C_k$$

such that every sample belongs to exactly one cluster:

$$C_j\cap C_\ell = \emptyset \ (j\ne\ell), \qquad \bigcup_{j=1}^kC_j = \{1, \dots, n\}.$$

In this chapter’s clustering scope, the final assignment is always crisp: one point, one cluster (or noise, for DBSCAN-type methods).

### Distance is the geometry of clustering

Clustering requires a notion of similarity or dissimilarity. Typical choices are Euclidean distance, Manhattan distance, cosine distance, or domain-specific dissimilarities such as dynamic time warping. (These are exactly the measures from §2.2: Euclidean and Manhattan in §2.2.2, cosine in §2.2.4; the norms behind them in §1.1.7.)

:::add Intuition
The distance measure is not a cosmetic choice. It determines what the algorithm considers “close,” so it determines which structures are even discoverable.
:::

## 6.1.2 Clustering as an Optimization Problem

Suppose cluster $C_j$ is represented by a prototype $\mathbf z_j$. A natural objective is to keep points close to the prototype of their own cluster:

$$\boxed{J(C, Z) = \sum_{j=1}^k\sum_{i\in C_j}d^2(\mathbf x_i, \mathbf z_j).}$$

With Euclidean distance this becomes the **within-cluster sum of squares** (WCSS):

$$\boxed{\text{WCSS} = \sum_{j=1}^k\sum_{i\in C_j}\|\mathbf x_i - \mathbf z_j\|_2^2.}$$

### Three equivalent ways to think about the same goal

**Compression / quantization.** Replace many points by only $k$ prototypes. Each point pays a reconstruction cost equal to its squared distance from its prototype.

**Geometric partition.** Each prototype claims a region of space consisting of points closest to it.

**Variance decomposition.** If $\bar{\mathbf x}$ is the global mean and $\mathbf z_j$ is the mean of cluster $j$,

$$\boxed{\text{TSS} = \text{WCSS} + \text{BCSS}.}$$

Here

$$\text{TSS} = \sum_{i=1}^n\|\mathbf x_i - \bar{\mathbf x}\|^2, \qquad \text{BCSS} = \sum_{j=1}^k|C_j|\,\|\mathbf z_j - \bar{\mathbf x}\|^2 .$$

(Write $\mathbf x_i - \bar{\mathbf x} = (\mathbf x_i - \mathbf z_j) + (\mathbf z_j - \bar{\mathbf x})$ and expand the square: the cross term is $2(\mathbf z_j - \bar{\mathbf x})^T\sum_{i\in C_j}(\mathbf x_i - \mathbf z_j) = 0$, because $\mathbf z_j$ is the mean of its cluster.) Because TSS is fixed for the dataset, reducing within-cluster scatter increases between-cluster separation.

:::def Keep this flow in mind
A good hard clustering tries to produce **compact** groups internally and **well-separated** groups externally.
:::

## 6.1.3 k-means Clustering

k-means is the most direct realization of the WCSS objective:

$$\boxed{J(C, Z) = \sum_{j=1}^k\sum_{i\in C_j}\|\mathbf x_i - \mathbf z_j\|_2^2.}$$

There are two unknowns at once: the assignments $C$ and the centroids $Z$. k-means solves the chicken-and-egg problem by **alternating** between them.

### Initialization

Vanilla k-means usually starts by choosing $k$ data points at random as the initial centroids:

$$\mathbf z_1^{(0)}, \dots, \mathbf z_k^{(0)}.$$

These are only starting guesses. After the first update, centroids generally cease to be actual observations.

:::add Clarification
**Centroid vs. data point.** A k-means centroid is an arithmetic mean, so it may lie between observations and need not appear anywhere in the dataset.
:::

### Step 1: assignment

For fixed centroids, every point chooses the nearest centroid:

$$\boxed{i\in C_j \iff j = \arg\min_{\ell\in\{1, \dots, k\}}\|\mathbf x_i - \mathbf z_\ell\|_2^2.}$$

This step optimizes the objective over assignments while holding the centroids fixed.

### Step 2: centroid update

For a fixed cluster $C_j$, solve

$$\min_{\mathbf z_j}\sum_{i\in C_j}\|\mathbf x_i - \mathbf z_j\|_2^2.$$

Differentiate:

$$\frac{\partial}{\partial\mathbf z_j}\sum_{i\in C_j}\|\mathbf x_i - \mathbf z_j\|_2^2 = -2\sum_{i\in C_j}(\mathbf x_i - \mathbf z_j).$$

Set to zero:

$$\sum_{i\in C_j}(\mathbf x_i - \mathbf z_j) = \mathbf 0$$

so

$$\sum_{i\in C_j}\mathbf x_i = |C_j|\,\mathbf z_j.$$

Therefore

$$\boxed{\mathbf z_j = \frac{1}{|C_j|}\sum_{i\in C_j}\mathbf x_i.}$$

The mean is not an arbitrary design choice: it is the exact minimizer of squared Euclidean distance. (Same idea as least squares, §3.2: squared error is minimized by an average. The objective is a convex quadratic in $\mathbf z_j$, §1.3.6, so the stationary point is the minimum.)

### Why the algorithm converges

The assignment step cannot increase $J$ because each point chooses its closest center. The centroid update cannot increase $J$ because the mean minimizes squared distance for a fixed cluster. Thus

$$\boxed{J^{(t+1)} \le J^{(t)}.}$$

Because only finitely many hard assignments exist (at most $k^n$), the algorithm eventually reaches a fixed assignment/local optimum.

:::def Important caution
Convergence does **not** mean global optimality. Different initializations can converge to different local minima.
:::

### Decision boundaries are linear

The boundary between centroids $\mathbf z_1$ and $\mathbf z_2$ is the set of points equally far from both:

$$\|\mathbf x - \mathbf z_1\|_2^2 = \|\mathbf x - \mathbf z_2\|_2^2.$$

Expanding and cancelling $\mathbf x^T\mathbf x$ gives

$$\boxed{\mathbf x^T(\mathbf z_2 - \mathbf z_1) = \frac12\big(\|\mathbf z_2\|_2^2 - \|\mathbf z_1\|_2^2\big).}$$

(Each side expands to $\mathbf x^T\mathbf x - 2\mathbf x^T\mathbf z_j + \|\mathbf z_j\|^2$; the $\mathbf x^T\mathbf x$ cancels, and what’s left is linear in $\mathbf x$.) This has the form $\mathbf w^T\mathbf x = b$, so the boundary is a line in 2D, a plane in 3D, and a hyperplane in general — the same kind of object as the SVM boundary in §3.1. Its normal vector is $\mathbf z_2 - \mathbf z_1$, so geometrically it is the **perpendicular bisector** between the two centroids.

:::def Exam-ready takeaway
This result explains k-means’ shape bias: nearest-centroid partitions are convex and separated by linear boundaries.
:::

### Stopping and preprocessing

Common stopping conditions are unchanged assignments, tiny centroid motion,

$$\big\|\mathbf z_j^{(t)} - \mathbf z_j^{(t-1)}\big\|_2 < \epsilon \quad \forall j,$$

small relative reduction in $J$, or a maximum iteration count. Since k-means uses Euclidean distance, features should usually be standardized (§2.1.4) so one large-scale feature does not dominate all distances.

## 6.1.4 Worked k-means Example: Two Full Iterations

Consider the ten 2D points

$$\begin{gathered} \mathbf x_1 = (1, 1),\ \mathbf x_2 = (1.5, 2),\ \mathbf x_3 = (3, 4),\ \mathbf x_4 = (5, 7),\ \mathbf x_5 = (3.5, 5),\\ \mathbf x_6 = (4.5, 5),\ \mathbf x_7 = (3.5, 4.5),\ \mathbf x_8 = (2, 2),\ \mathbf x_9 = (8, 8),\ \mathbf x_{10} = (9, 11). \end{gathered}$$

Let $k = 2$ and initialize

$$\boxed{\mathbf z_1^{(0)} = (1, 1), \qquad \mathbf z_2^{(0)} = (5, 7).}$$

### Iteration 0: assignment

Squared Euclidean distance is

$$d^2(\mathbf x_i, \mathbf z_j) = (x_{i1} - z_{j1})^2 + (x_{i2} - z_{j2})^2.$$

For example,

$$\begin{aligned} d^2(\mathbf x_2, \mathbf z_1^{(0)}) &= (1.5 - 1)^2 + (2 - 1)^2 = 1.25,\\ d^2(\mathbf x_2, \mathbf z_2^{(0)}) &= (1.5 - 5)^2 + (2 - 7)^2 = 37.25, \end{aligned}$$

so $\mathbf x_2\in C_1$. For $\mathbf x_3 = (3, 4)$ both distances are 13, so a tie rule assigns it to the lower-index cluster.

| Point | $d^2(\mathbf x_i, \mathbf z_1^{(0)})$ | $d^2(\mathbf x_i, \mathbf z_2^{(0)})$ | Assignment |
|---|---|---|---|
| $(1, 1)$ | 0.00 | 52.00 | $C_1$ |
| $(1.5, 2)$ | 1.25 | 37.25 | $C_1$ |
| $(3, 4)$ | 13.00 | 13.00 | $C_1$ (tie) |
| $(5, 7)$ | 52.00 | 0.00 | $C_2$ |
| $(3.5, 5)$ | 22.25 | 6.25 | $C_2$ |
| $(4.5, 5)$ | 28.25 | 4.25 | $C_2$ |
| $(3.5, 4.5)$ | 18.50 | 8.50 | $C_2$ |
| $(2, 2)$ | 2.00 | 34.00 | $C_1$ |
| $(8, 8)$ | 98.00 | 10.00 | $C_2$ |
| $(9, 11)$ | 164.00 | 32.00 | $C_2$ |

Thus

$$C_1^{(1)} = \{\mathbf x_1, \mathbf x_2, \mathbf x_3, \mathbf x_8\}, \qquad C_2^{(1)} = \{\mathbf x_4, \mathbf x_5, \mathbf x_6, \mathbf x_7, \mathbf x_9, \mathbf x_{10}\}.$$

The WCSS at this stage is

$$\boxed{\text{WCSS}^{(0)} = 77.25.}$$

(It is just the sum of the smaller number in each row: $0 + 1.25 + 13 + 0 + 6.25 + 4.25 + 8.5 + 2 + 10 + 32 = 77.25$.)

:::fig km0
:::

:::cap
Initial centers and first hard assignments.
:::

### Update the centroids

For $C_1$:

$$\begin{aligned} \mathbf z_1^{(1)} &= \tfrac14\big[(1, 1) + (1.5, 2) + (3, 4) + (2, 2)\big]\\ &= \boxed{(1.875,\ 2.25)}. \end{aligned}$$

For $C_2$:

$$\begin{aligned} \mathbf z_2^{(1)} &= \tfrac16\big[(5, 7) + (3.5, 5) + (4.5, 5) + (3.5, 4.5) + (8, 8) + (9, 11)\big]\\ &= \boxed{(5.5833,\ 6.75)}. \end{aligned}$$

Notice that neither updated centroid is required to be an observed sample.

### Iteration 1: reassign

Using the new centroids, the point $\mathbf x_7 = (3.5, 4.5)$ now has

$$d^2(\mathbf x_7, \mathbf z_1^{(1)}) = 7.7031, \qquad d^2(\mathbf x_7, \mathbf z_2^{(1)}) = 9.4028,$$

so it switches from $C_2$ to $C_1$.

$$\boxed{C_1^{(2)} = \{\mathbf x_1, \mathbf x_2, \mathbf x_3, \mathbf x_7, \mathbf x_8\}, \qquad C_2^{(2)} = \{\mathbf x_4, \mathbf x_5, \mathbf x_6, \mathbf x_9, \mathbf x_{10}\}.}$$

The objective decreases to

$$\boxed{\text{WCSS}^{(1)}\approx63.82.}$$

:::add Added note
**Both substeps decrease $J$, and you can see each one.** With the *old* assignment but the *new* centroids, the WCSS is already $65.52$ (the update step: $77.25\to65.52$). Reassigning $\mathbf x_7$ then gives $63.82$ (the assignment step: $65.52\to63.82$). That’s the $J^{(t+1)}\le J^{(t)}$ argument from §6.1.3, with numbers.
:::

:::fig km1
:::

:::cap
After the first centroid update, $\mathbf x_7$ switches clusters.
:::

Updating again gives

$$\boxed{\mathbf z_1^{(2)} = (2.2,\ 2.7), \qquad \mathbf z_2^{(2)} = (6.0,\ 7.2).}$$

:::fig km2
:::

:::cap
After the second update, the centroids have moved closer to the centers of their assigned groups.
:::

:::add Added note
**Where it actually stops.** The example stops after two iterations, but the algorithm doesn’t. With $\mathbf z^{(2)}$, $\mathbf x_5 = (3.5, 5)$ moves to $C_1$ (WCSS $56.29$); after the next update $\mathbf x_6 = (4.5, 5)$ follows (WCSS $48.29$). One more update gives $\mathbf z_1 = (2.714,\ 3.357)$, $\mathbf z_2 = (7.333,\ 8.667)$, nothing moves anymore, and the final WCSS is $43.12$ with $C_1 = \{\mathbf x_1, \mathbf x_2, \mathbf x_3, \mathbf x_5, \mathbf x_6, \mathbf x_7, \mathbf x_8\}$, $C_2 = \{\mathbf x_4, \mathbf x_9, \mathbf x_{10}\}$.
:::

:::def Keep this flow in mind
The entire algorithm is the loop

$$\boxed{\text{initialize} \to \text{assign to nearest center} \to \text{take means} \to \text{repeat}.}$$

The objective decreases because each substep optimizes one block of variables while holding the other fixed.
:::

:::viz kmeans | Step through assign and update, or drag a centroid and watch the points and the bisector follow. It opens on the notes’ initial centroids.
:::

## 6.1.5 Limitations of k-means and k-means++

### Initialization sensitivity

Bad initial centroids can send k-means to a poor local optimum. Choosing all initial centers inside one natural group does not necessarily prevent convergence; it simply makes a bad final solution more likely.

### Shape bias and unequal densities

Squared Euclidean distance to means favors roughly spherical, convex, similarly sized groups. Curved or nested structures violate this geometry.

:::fig shapes
:::

:::cap
k-means struggles when the natural groups are nested or curved: the cut is always a straight bisector (§6.1.3).
:::

### Outliers and high dimensions

The mean is non-robust: extreme observations can pull centroids away from the main mass. In high dimensions, distances also concentrate, reducing their discriminative value (the curse of dimensionality, §2.2.3).

### k-means++: smarter initialization

k-means++ changes **only the initialization**. Choose the first center uniformly from the data. For every point, compute its distance to the nearest chosen center:

$$D(\mathbf x_i) = \min_{\mathbf z_j\in Z}\|\mathbf x_i - \mathbf z_j\|_2.$$

Choose the next center with probability

$$\boxed{P(\mathbf x_i\text{ chosen}) = \frac{D(\mathbf x_i)^2}{\sum_{\ell=1}^nD(\mathbf x_\ell)^2}.}$$

Far-away points receive more probability, encouraging well-separated seeds. (It’s a PMF over the data points, §1.2.1: nonnegative weights divided by their sum.)

:::fig init
:::

:::cap
k-means++ reduces the chance that several starting centers fall in the same natural group.
:::

:::ex Worked example
Suppose the distances to the nearest chosen center are

$$D(\mathbf x_1) = 1, \qquad D(\mathbf x_2) = 2, \qquad D(\mathbf x_3) = 4.$$

After squaring, the weights are $1, 4, 16$ and sum to 21. Therefore

$$P(\mathbf x_1) = \frac{1}{21}, \qquad P(\mathbf x_2) = \frac{4}{21}, \qquad P(\mathbf x_3) = \frac{16}{21}.$$

The farthest point is far more likely to become the next center. (Points already chosen have $D = 0$, so they can never be picked twice.)
:::

:::viz kmeanspp | Click a point to choose the first seed; dot size shows each point’s probability of becoming the next one.
:::

## 6.1.6 k-medoids: Replace the Mean by a Real Observation

The mean is meaningful for Euclidean squared distance, but it can be fragile or inappropriate for other dissimilarities. k-medoids replaces the centroid by a **medoid**: an actual data point that minimizes total dissimilarity to the rest of its cluster. For cluster $C_j$,

$$\boxed{\mathbf x_{m_j} = \arg\min_{\mathbf x_m\in C_j}\sum_{\mathbf x_i\in C_j}\delta(\mathbf x_i, \mathbf x_m).}$$

The method can work with Euclidean, Manhattan, cosine, edit distance, dynamic time warping, and many other dissimilarities. (The search is only over the cluster’s own points, so no derivative is needed — that’s why any $\delta$ works.)

:::fig medoid
:::

:::cap
A single extreme value can drag a mean far away, whereas a medoid must remain an observed sample.
:::

:::ex Worked example
For the 1D cluster $\{1, 2, 3, 100\}$, the mean is

$$\bar x = 26.5.$$

Using absolute distance, total dissimilarity is

| candidate | total distance |
|---|---|
| 1 | $1 + 2 + 99 = 102$ |
| 2 | $1 + 1 + 98 = 100$ |
| 3 | $2 + 1 + 97 = 100$ |
| 100 | $99 + 98 + 97 = 294$ |

So 2 or 3 can serve as the medoid. The outlier does not drag the representative toward 100.
:::

:::viz medoid | Drag the outlier: the mean follows it, the medoid does not.
:::

The classical **PAM** algorithm alternates assignment to the nearest medoid with discrete swap attempts: replace a current medoid by a non-medoid point if the swap decreases total dissimilarity.

:::def Exam-ready takeaway
**k-means:** representative is an arithmetic mean and may be artificial.\
**k-medoids:** representative is an actual observation and can use general dissimilarities.
:::

## 6.1.7 Kernel k-means: Change the Geometry

When clusters are curved or nested, changing the representative is not enough. Kernel k-means maps the data into a feature space

$$\phi: \mathbb R^d \to \mathcal H$$

and runs k-means on $\phi(\mathbf x_i)$ instead of $\mathbf x_i$ (the same lifting idea as §3.3.2). The feature-space centroid for cluster $C_j$ is

$$\boldsymbol\mu_j = \frac{1}{|C_j|}\sum_{i\in C_j}\phi(\mathbf x_i),$$

and the assignment depends on

$$\|\phi(\mathbf x) - \boldsymbol\mu_j\|_{\mathcal H}^2.$$

### Kernelizing the distance

Expand:

$$\|\phi(\mathbf x) - \boldsymbol\mu_j\|^2 = \langle\phi(\mathbf x), \phi(\mathbf x)\rangle - 2\langle\phi(\mathbf x), \boldsymbol\mu_j\rangle + \langle\boldsymbol\mu_j, \boldsymbol\mu_j\rangle.$$

Using

$$K(\mathbf x, \mathbf y) = \langle\phi(\mathbf x), \phi(\mathbf y)\rangle,$$

we obtain

$$\boxed{\|\phi(\mathbf x) - \boldsymbol\mu_j\|^2 = K(\mathbf x, \mathbf x) - \frac{2}{|C_j|}\sum_{i\in C_j}K(\mathbf x, \mathbf x_i) + \frac{1}{|C_j|^2}\sum_{i, i'\in C_j}K(\mathbf x_i, \mathbf x_{i'}).}$$

No explicit feature map is needed. (Exactly the kernel trick of §3.3.5: everything was a dot product, so swap each dot product for $K$.)

:::fig kernel
:::

:::cap
Conceptual picture: a nonlinear arrangement in input space may become easy to separate in a suitable feature space (here simply $\|\mathbf x\|^2$).
:::

A common choice is the RBF kernel

$$K(\mathbf x, \mathbf y) = \exp\!\left(-\frac{\|\mathbf x - \mathbf y\|_2^2}{2\sigma^2}\right).$$

(For RBF, $K(\mathbf x, \mathbf x) = 1$ always, so the first term is the same for every cluster and only the last two terms decide the assignment.) The drawback is computational: storing the full kernel matrix requires $O(n^2)$ memory.

## 6.1.8 Density-Based Clustering and DBSCAN

Centroid methods ask which prototype is nearest. Density-based clustering asks a different question:

$$\boxed{\text{Is this point part of a sufficiently dense connected region?}}$$

This allows **arbitrary cluster shapes**, **automatic noise detection**, and **no need to specify the number of clusters** in advance.

### The two DBSCAN parameters

For a point $p$, define the $\epsilon$-neighborhood

$$\boxed{N_\epsilon(p) = \{q : d(p, q)\le\epsilon\}.}$$

The two parameters are:

- $\epsilon$: how far we look around a point,
- minPts: how many nearby points are required to call the region dense.

### Core, border, and noise points

A **core point** satisfies

$$\boxed{|N_\epsilon(p)|\ge\text{minPts}.}$$

A **border point** is not core but lies in the neighborhood of some core point. A **noise point** is neither core nor border.

:::def Keep this flow in mind
**Core** $\Rightarrow$ join a cluster and expand it.\
**Border** $\Rightarrow$ join a cluster but do not expand from it.\
**Noise** $\Rightarrow$ belongs to no dense region.
:::

### Density reachability

$q$ is **directly density-reachable** from $p$ if $p$ is core and $q\in N_\epsilon(p)$. This relation is asymmetric when $q$ is border.

$p$ is **density-reachable** from $q$ if there exists a chain

$$q = p_0, p_1, \dots, p_\ell = p$$

where each $p_{i+1}$ is directly density-reachable from $p_i$.

Two points are **density-connected** if both are density-reachable from a common point. A DBSCAN cluster is a maximal set of density-connected points.

### Algorithmic view

DBSCAN can be viewed as a graph search over dense neighborhoods:

1. Find an unvisited core point and start a new cluster.
2. Add all points in its $\epsilon$-neighborhood.
3. Expand recursively/BFS/DFS from core neighbors.
4. Add border points but never expand from them.
5. After all clusters finish growing, mark unassigned points as noise.

A naive implementation is $O(n^2)$ because repeated neighborhood queries may compare each point against all others. Spatial indexing can approach roughly $O(n\log n)$ in low/moderate dimensions.

## 6.1.9 Worked DBSCAN Example: Three Parameter Settings

Use the six points

$$A = (1, 2), \quad B = (2, 2), \quad C = (2, 3), \quad D = (8, 7), \quad E = (8, 8), \quad F = (25, 80).$$

For this worked example, the neighborhood convention **excludes the point itself**:

$$N_\epsilon(p) = \{q\ne p : d(p, q)\le\epsilon\}.$$

:::add Added note
**Watch the convention.** Many textbooks and libraries (scikit-learn’s min_samples, for one) *count the point itself*, so every $|N_\epsilon(p)|$ below would be one larger. Under that convention Case 1 already makes $A, B, C$ core. On an exam, state which convention you use before counting.
:::

### Case 1: $\epsilon = 2$, minPts $= 3$

The neighborhoods are

| $p$ | $N_2(p)$ | $\vert N_2(p)\vert $ |
|---|---|---|
| $A$ | $\{B, C\}$ | 2 |
| $B$ | $\{A, C\}$ | 2 |
| $C$ | $\{A, B\}$ | 2 |
| $D$ | $\{E\}$ | 1 |
| $E$ | $\{D\}$ | 1 |
| $F$ | $\emptyset$ | 0 |

(The distances that matter: $d(A, B) = d(B, C) = 1$, $d(A, C) = \sqrt2\approx1.41$, $d(D, E) = 1$; everything else is far more than 2.) No point has at least three neighbors, so there are no core points and therefore no cluster can grow:

$$\boxed{A, B, C, D, E, F\text{ are all noise.}}$$

### Case 2: $\epsilon = 2$, minPts $= 2$

The neighborhoods are unchanged, but now $A, B, C$ each satisfy the core condition. Starting at $A$ reaches $B$ and $C$, and expanding from them adds nothing else:

$$\boxed{C_1 = \{A, B, C\}, \qquad D, E, F\text{ are noise.}}$$

($D$ and $E$ each have only one neighbor, so they are not core, and neither is near a core point.)

### Case 3: $\epsilon = 8$, minPts $= 3$

Now

| $p$ | $N_8(p)$ | $\vert N_8(p)\vert $ |
|---|---|---|
| $A$ | $\{B, C\}$ | 2 |
| $B$ | $\{A, C, D\}$ | 3 |
| $C$ | $\{A, B, D, E\}$ | 4 |
| $D$ | $\{B, C, E\}$ | 3 |
| $E$ | $\{C, D\}$ | 2 |
| $F$ | $\emptyset$ | 0 |

(The close calls: $d(B, D) = \sqrt{61}\approx7.81$ and $d(C, E) = \sqrt{61}\approx7.81$ are inside 8; $d(A, D) = \sqrt{74}\approx8.60$ and $d(B, E) = \sqrt{72}\approx8.49$ are just outside.) Therefore

$$\boxed{\text{core} = \{B, C, D\}.}$$

$A$ lies near core points $B$ and $C$, so $A$ is border. $E$ lies near core points $C$ and $D$, so $E$ is border. $F$ is not near any core point and remains noise:

$$\boxed{\text{border} = \{A, E\}, \qquad \text{noise} = \{F\}.}$$

Growing from $B$ reaches $C$ and $D$, and their neighborhoods bring in $A$ and $E$:

$$\boxed{C_1 = \{A, B, C, D, E\}, \qquad F\text{ is noise.}}$$

:::fig dbscan
:::

:::cap
Case 3: core points propagate the cluster, border points attach to it, and the distant point remains noise. Dashed circles indicate the $\epsilon$ scale around the core points.
:::

:::def Exam-ready takeaway
Increasing $\epsilon$ enlarges neighborhoods and tends to connect/merge regions. Decreasing minPts makes the density requirement easier and tends to create more core points.
:::

:::viz dbscan | Slide $\epsilon$ and minPts, or jump to the three cases. Switch the neighbourhood convention to see Case 1 change.
:::

## 6.1.10 Choosing DBSCAN Parameters

### Choosing minPts

For low-dimensional data, minPts values around 3–5 are common. Higher-dimensional data usually needs a larger value because local neighborhoods become sparser.

### Choosing $\epsilon$ with a k-distance plot

Set $k = $ minPts. For every point, compute the distance to its $k$-th nearest neighbor, sort the distances, and plot them. Dense-cluster points have relatively small $k$-distances; sparse points/noise rise sharply. Choose $\epsilon$ near the **knee**. (Same “elbow” reasoning as choosing $k$ in k-NN, §3.3.14.)

:::fig kdist
:::

:::cap
The knee separates the slowly varying dense-region distances from the rapidly increasing sparse/noise distances.
:::

### Strengths and limitations

**Strengths:** arbitrary shapes, automatic noise detection, no need to specify $k$.

**Limitations:** sensitivity to $\epsilon$ and minPts, high-dimensional distance issues, and difficulty with clusters of very different density.

## 6.1.11 HDBSCAN: DBSCAN Across Many Density Scales

DBSCAN uses one global density scale. If one cluster is dense and another is sparse, no single $\epsilon$ may work well for both. HDBSCAN addresses this by building a **hierarchy across density scales** and selecting clusters that remain **stable** over a substantial range.

:::fig density
:::

:::cap
A single global neighborhood scale can be awkward when cluster densities differ substantially: an $\epsilon$ small enough to keep the noise out of the dense cluster fragments the sparse one.
:::

### Core distance

For $k = $ minPts,

$$\boxed{\text{core}_k(p) = \text{distance from } p \text{ to its } k\text{-th nearest neighbor}.}$$

Dense regions have small core distance; sparse regions have large core distance.

### Mutual reachability distance

HDBSCAN modifies pairwise distance to

$$\boxed{d_{mr}(p, q) = \max\{\text{core}_k(p),\ \text{core}_k(q),\ d(p, q)\}.}$$

A point in a sparse region therefore remains effectively far away even if it happens to lie close to another point.

:::ex With the DBSCAN points, $k = 2$ (self excluded)
Core distances (distance to the 2nd nearest neighbor): $\text{core}(B) = 1$; $\text{core}(A) = \text{core}(C) = \sqrt2\approx1.41$; $\text{core}(D) = \sqrt{52}\approx7.21$ (its 2nd neighbor is $C$); $\text{core}(E) = \sqrt{61}\approx7.81$.

$$d_{mr}(A, B) = \max\{1.41, 1, 1\} = 1.41, \qquad d_{mr}(D, E) = \max\{7.21, 7.81, 1\} = 7.81.$$

$D$ and $E$ are only 1 apart, but as a lone pair they are not dense at $k = 2$, so HDBSCAN treats them as $7.81$ apart — the same scale as their distance to the $\{A, B, C\}$ group.
:::

### Hierarchy and stability

Build a graph weighted by mutual-reachability distance, construct a **minimum spanning tree**, and vary the allowed distance scale. Small groups merge into larger groups, producing a hierarchy. HDBSCAN then condenses the hierarchy, removes tiny transient branches, and prefers clusters that persist across a large range of density levels.

:::add Intuition
The most useful mental model is

$$\boxed{\text{HDBSCAN} \approx \text{DBSCAN over many } \epsilon \text{ values} + \text{stability-based selection.}}$$
:::

Important parameters are **min samples**, which controls how conservative the local-density estimate is, and **min cluster size**, which sets the smallest group considered meaningful. For this course, the conceptual pipeline matters more than a full numerical HDBSCAN derivation.

## 6.1.12 Quick Reference

|{stack}
| Concept | Formula / rule | Remember |
|---|---|---|
| **Hard clustering** | $C_j\cap C_\ell = \emptyset$, $\bigcup_jC_j = \{1, \dots, n\}$ | one point, one cluster (or noise) |
| **WCSS** | $\sum_j\sum_{i\in C_j}\\vert \mathbf x_i - \mathbf z_j\\vert _2^2$ | the k-means objective |
| **Variance split** | TSS $=$ WCSS $+$ BCSS | TSS fixed: compact $\Leftrightarrow$ separated |
| **Assignment** | $i\in C_j \iff j = \arg\min_\ell\\vert \mathbf x_i - \mathbf z_\ell\\vert ^2$ | nearest centroid |
| **Update** | $\mathbf z_j = \frac{1}{\vert C_j\vert }\sum_{i\in C_j}\mathbf x_i$ | mean minimizes squared distance |
| **Convergence** | $J^{(t+1)}\le J^{(t)}$ | local optimum only |
| **Boundary** | $\mathbf x^T(\mathbf z_2 - \mathbf z_1) = \frac12(\\vert \mathbf z_2\\vert ^2 - \\vert \mathbf z_1\\vert ^2)$ | perpendicular bisector $\Rightarrow$ convex cells |
| **k-means++** | $P(\mathbf x_i) = D(\mathbf x_i)^2/\sum_\ell D(\mathbf x_\ell)^2$ | spread-out seeds |
| **k-medoids** | $\arg\min_{\mathbf x_m\in C_j}\sum_{i\in C_j}\delta(\mathbf x_i, \mathbf x_m)$ | real observation; any dissimilarity |
| **Kernel k-means** | $K(\mathbf x, \mathbf x) - \frac{2}{\vert C_j\vert }\sum K(\mathbf x, \mathbf x_i) + \frac{1}{\vert C_j\vert ^2}\sum K(\mathbf x_i, \mathbf x_{i'})$ | curved clusters; $O(n^2)$ memory |
| **$\epsilon$-neighborhood** | $N_\epsilon(p) = \{q : d(p, q)\le\epsilon\}$ | say if $p$ counts itself |
| **Core / border / noise** | core: $\vert N_\epsilon(p)\vert \ge$ minPts; border: near a core; noise: neither | core expands, border doesn’t |
| **DBSCAN cluster** | maximal density-connected set | any shape, no $k$ |
| **Choosing $\epsilon$** | knee of the sorted $k$-distance plot, $k = $ minPts | minPts $\approx$ 3–5 in low $d$ |
| **Core distance** | distance to the $k$-th nearest neighbor | small = dense |
| **Mutual reachability** | $\max\{\text{core}_k(p), \text{core}_k(q), d(p, q)\}$ | sparse points stay far |
| **HDBSCAN** | MST over $d_{mr}$ $\to$ hierarchy $\to$ stable clusters | DBSCAN over many $\epsilon$ |
