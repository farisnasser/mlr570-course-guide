:::plain
**The flow:** why autoencoders $\to$ vanilla AE: encoder, bottleneck, decoder, reconstruction loss $\to$ linear AE and PCA $\to$ denoising AE $\to$ sparse AE (KL activity penalty) $\to$ variational AE: encoder outputs a distribution, ELBO, reparameterization, generation $\to$ one-page comparison $\to$ exam checklist.
:::

## 6.2.1 Why Autoencoders?

High-dimensional data often contains redundancy: the observed vector may live in $\mathbb R^d$, while its meaningful structure is controlled by far fewer degrees of freedom. Autoencoders learn a representation directly from the input **without needing external labels**. The basic pipeline is

$$\boxed{\mathbf x \xrightarrow{\text{encoder}} \mathbf z \xrightarrow{\text{decoder}} \hat{\mathbf x}}$$

with the training goal

$$\boxed{\hat{\mathbf x}\approx\mathbf x.}$$

:::fig ae-pipeline
:::

### Vanilla autoencoder

The encoder and decoder are

$$\boxed{\mathbf z = E(\mathbf x;\theta_E), \qquad \hat{\mathbf x} = G(\mathbf z;\theta_G) = G(E(\mathbf x)).}$$

For an **undercomplete** AE, $k < d$, forcing information through a bottleneck. An **overcomplete** AE has $k\ge d$ and may learn a trivial identity map unless additional regularization is imposed.

The usual reconstruction objective is

$$\boxed{\mathcal L(\theta_E, \theta_G) = \frac1n\sum_{i=1}^n\|\mathbf x_i - G(E(\mathbf x_i))\|_2^2.}$$

The input acts as its own target, so no external label is required. ($E$ and $G$ are ordinary feedforward networks from §4.2, and this is the MSE loss of §4.2.6 with $\mathbf y = \mathbf x$: training is the same forward pass, backprop, gradient step loop, §4.2.18.)

:::ex Worked example
A $28\times28$ grayscale image has $d = 784$ input values. An encoder might compress it to $\mathbf z\in\mathbb R^{16}$, then the decoder reconstructs 784 output values. A very small latent dimension gives strong compression but usually higher reconstruction error; increasing the latent dimension improves reconstruction until returns diminish. ($784/16 = 49$: every latent number has to summarize 49 pixels.)
:::

## 6.2.2 Linear Autoencoders and the Connection to PCA

For a one-layer linear AE,

$$\mathbf z = W_E\mathbf x, \qquad \hat{\mathbf x} = W_D\mathbf z = W_DW_E\mathbf x$$

with

$$W_E\in\mathbb R^{k\times d}, \qquad W_D\in\mathbb R^{d\times k}.$$

Training minimizes

$$\frac1n\sum_i\|\mathbf x_i - W_DW_E\mathbf x_i\|_2^2.$$

For centered data, PCA (§2.1.8) with top-$k$ principal directions $U_k\in\mathbb R^{d\times k}$ uses

$$\boxed{\mathbf z_i = U_k^T\mathbf x_i, \qquad \hat{\mathbf x}_i = U_kU_k^T\mathbf x_i.}$$

The optimal linear undercomplete AE spans the same principal subspace as PCA. With suitable tied-weight/orthogonality constraints, one can identify $W_E = U_k^T$ and $W_D = U_k$ directly.

:::add Added note
**Why PCA must win here.** $W_DW_E$ has rank at most $k$, so stacking the reconstructions as a matrix, the AE is looking for the best rank-$k$ approximation of the data matrix. By Eckart–Young (§1.1.8), the best rank-$k$ approximation keeps the top $k$ singular directions — which are exactly the top $k$ principal directions. So gradient descent on a linear AE can at best rediscover PCA’s subspace (the individual weights are only pinned down up to an invertible $k\times k$ mixing: $W_DW_E = (W_DM^{-1})(MW_E)$).
:::

:::def Exam-ready takeaway
A linear undercomplete autoencoder trained with MSE does not provide fundamentally more expressive power than PCA. **Nonlinear activations** are what let an AE capture nonlinear structure (the same collapse argument as §4.2.4).
:::

:::viz linear-ae | Drag the direction $\mathbf w$ (or its point on the error curve), or let gradient descent turn it. The minimum sits exactly on the PCA direction.
:::

## 6.2.3 Denoising Autoencoders

A powerful vanilla AE may learn to copy nuisance variation. A denoising AE deliberately corrupts the input and asks the network to recover the **clean** original:

$$\boxed{\tilde{\mathbf x}\sim q_D(\tilde{\mathbf x}\mid\mathbf x), \qquad \hat{\mathbf x} = G(E(\tilde{\mathbf x}))\approx\mathbf x.}$$

Possible corruption mechanisms include Gaussian noise, salt-and-pepper noise, and masking noise.

:::fig dae
:::

The objective is

$$\boxed{\mathcal L_{\text{DAE}} = \frac1n\sum_i\|\mathbf x_i - G(E(\tilde{\mathbf x}_i))\|_2^2.}$$

Because the input and target differ, the network cannot succeed by simply copying every observed coordinate; it must learn features **stable under corruption**.

## 6.2.4 Sparse Autoencoders

Sparse AEs encourage only a small fraction of latent neurons to be active for a typical input. Let $h_j(\mathbf x_i)$ be activation of latent neuron $j$ and define its average activation

$$\boxed{\hat\rho_j = \frac1N\sum_{i=1}^Nh_j(\mathbf x_i).}$$

Choose a small target activity $\rho$ (for example 0.05) and penalize deviation using Bernoulli KL divergence:

$$\boxed{\text{KL}(\rho\,\|\,\hat\rho_j) = \rho\log\frac{\rho}{\hat\rho_j} + (1 - \rho)\log\frac{1 - \rho}{1 - \hat\rho_j}.}$$

(It compares a “on with probability $\rho$” coin with a “on with probability $\hat\rho_j$” coin; it is $\ge0$ and equals 0 only when $\hat\rho_j = \rho$. It assumes activations in $(0,1)$, e.g. sigmoid units, §4.2.9.) The total loss is

$$\boxed{\mathcal L_{\text{SAE}} = \frac1n\sum_i\|\mathbf x_i - \hat{\mathbf x}_i\|_2^2 + \beta\sum_{j=1}^m\text{KL}(\rho\,\|\,\hat\rho_j).}$$

$\rho$ sets the target sparsity; $\beta$ sets how strongly sparsity matters (the same role as $\lambda$ in ridge, §3.2).

:::fig sparse-bars
:::

:::cap
Conceptual effect of the target activity: smaller $\rho$ encourages fewer active latent units.
:::

:::ex Worked example
Take $\rho = 0.05$ but suppose one latent neuron has average activity $\hat\rho = 0.20$. Then

$$\text{KL}(0.05\,\|\,0.20) = 0.05\log\frac{0.05}{0.20} + 0.95\log\frac{0.95}{0.80}\approx0.094.$$

(Natural log: $0.05(-1.386) + 0.95(0.172) = -0.069 + 0.163\approx0.094$.) If $\hat\rho = \rho$, the KL penalty is exactly zero. The farther average activity moves from the target, the larger the penalty.
:::

:::viz kl-sparse | Drag $\hat\rho$ along the curve and change the target $\rho$. It opens on the worked example.
:::

## 6.2.5 Variational Autoencoders (VAEs)

A vanilla AE maps each input to a deterministic latent point. Nothing forces those latent points to fill a smooth, easily sampled region. A VAE instead defines a **probabilistic** latent model.

### Encoder outputs a distribution

The encoder approximates the posterior with

$$\boxed{q_\phi(\mathbf z\mid\mathbf x) = \mathcal N\big(\mathbf z;\ \boldsymbol\mu_\phi(\mathbf x),\ \text{diag}(\boldsymbol\sigma_\phi^2(\mathbf x))\big).}$$

Thus the encoder outputs a **mean vector and variance vector**, not one fixed $\mathbf z$. The prior is usually

$$\boxed{p(\mathbf z) = \mathcal N(\mathbf 0, I).}$$

The decoder models $p_\theta(\mathbf x\mid\mathbf z)$.

:::fig vae-diagram
:::

### ELBO: reconstruction plus latent regularization

The VAE optimizes the **evidence lower bound**

$$\boxed{\log p_\theta(\mathbf x)\ \ge\ \mathbb E_{q_\phi(\mathbf z\mid\mathbf x)}\big[\log p_\theta(\mathbf x\mid\mathbf z)\big] - \text{KL}\big(q_\phi(\mathbf z\mid\mathbf x)\,\|\,p(\mathbf z)\big).}$$

Equivalently, minimize the negative ELBO:

$$\boxed{\mathcal L_{\text{VAE}}(\mathbf x) = -\mathbb E_{q_\phi(\mathbf z\mid\mathbf x)}\big[\log p_\theta(\mathbf x\mid\mathbf z)\big] + \text{KL}\big(q_\phi(\mathbf z\mid\mathbf x)\,\|\,p(\mathbf z)\big).}$$

The first term is a **reconstruction** term; the second encourages each approximate posterior to remain close to the simple prior. (With a Gaussian decoder, $-\log p_\theta(\mathbf x\mid\mathbf z)$ is a scaled squared error — the MLE-is-least-squares link from §3.2 — so the first term is basically the vanilla AE loss.)

For a Gaussian encoder and standard-normal prior,

$$\boxed{\text{KL}\big(q_\phi(\mathbf z\mid\mathbf x)\,\|\,p(\mathbf z)\big) = \frac12\sum_{j=1}^k\big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\big).}$$

(Each term is 0 exactly when $\mu_j = 0$ and $\sigma_j = 1$: the KL pulls every code toward $\mathcal N(0, 1)$. The $\mu_j^2$ part stops codes drifting far away; the $\sigma_j^2 - \log\sigma_j^2$ part stops $\sigma_j$ collapsing to 0, which would turn the VAE back into a plain AE.)

:::ex KL term with numbers
One latent dimension with $\mu = 1$, $\sigma = 0.5$:   $\tfrac12\big(1 + 0.25 - \ln0.25 - 1\big) = \tfrac12(0.25 + 1.386)\approx0.818$.   With $\mu = 0$, $\sigma = 1$: $\tfrac12(0 + 1 - 0 - 1) = 0$.
:::

### Reparameterization trick

Direct random sampling is awkward for backpropagation. Rewrite the sample as

$$\boxed{\boldsymbol\epsilon\sim\mathcal N(\mathbf 0, I), \qquad \mathbf z = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\epsilon.}$$

The randomness is isolated in $\boldsymbol\epsilon$, so for a fixed sampled $\boldsymbol\epsilon$, $\mathbf z$ is differentiable with respect to $\boldsymbol\mu$ and $\boldsymbol\sigma$. (It works because if $\epsilon\sim\mathcal N(0,1)$ then $\mu + \sigma\epsilon\sim\mathcal N(\mu, \sigma^2)$, §1.2.2: same distribution, but now $\mu$ and $\sigma$ sit in an ordinary formula on the computational graph, §4.2.10.)

:::ex Worked example
If a one-dimensional latent variable has $\mu = 1$, $\sigma = 0.5$, and the sampled noise is $\epsilon = -0.4$, then

$$z = 1 + (0.5)(-0.4) = \boxed{0.8}.$$

Backpropagation can differentiate this expression with respect to both $\mu$ and $\sigma$: $\dfrac{\partial z}{\partial\mu} = 1$, $\dfrac{\partial z}{\partial\sigma} = \epsilon = -0.4$.
:::

:::viz vae | Change $\mu$ and $\sigma$, drag or resample $\epsilon$. It opens on the worked example.
:::

### Why VAEs are generative

After training, latent codes are regularized toward the region described by $\mathcal N(\mathbf 0, I)$. We can therefore generate without an input:

$$\boxed{\mathbf z\sim\mathcal N(\mathbf 0, I) \to \text{decoder} \to \text{new sample.}}$$

:::fig prior
:::

:::cap
A simple prior gives a known region of latent space from which we can sample (400 draws of $\mathcal N(\mathbf 0, I)$; most fall inside $\|\mathbf z\| = 2$).
:::

## 6.2.6 One-Page Conceptual Comparison

| Method | What changes? | Main purpose |
|---|---|---|
| **Vanilla AE** | $\mathbf x\to\mathbf z\to\hat{\mathbf x}$ | compression and representation learning |
| **Linear AE** | linear encoder/decoder | same principal subspace as PCA |
| **Denoising AE** | corrupt input $\tilde{\mathbf x}$, target clean $\mathbf x$ | robust features, avoid trivial copying |
| **Sparse AE** | add activity penalty | force few latent units to be active |
| **VAE** | encoder outputs a distribution; add KL regularization | structured latent space and principled generation |

## 6.2.7 Final Exam Checklist

You should be able to do the following without notes:

- write the k-means WCSS objective and perform assignment/update steps;
- derive why the k-means centroid is the arithmetic mean;
- explain why k-means boundaries are linear and why that causes shape bias;
- explain why random initialization can give a bad local optimum and how k-means++ changes seeding;
- distinguish centroid vs medoid and explain outlier robustness;
- derive the kernel k-means feature-space distance using kernel inner products;
- classify DBSCAN points as core, border, or noise and grow a cluster through core points;
- predict qualitatively what happens when $\epsilon$ or minPts changes;
- explain the $k$-distance elbow and DBSCAN’s varying-density limitation;
- explain HDBSCAN conceptually via core distance, mutual reachability, hierarchy, and stability;
- write the vanilla AE pipeline and reconstruction loss;
- explain linear AE $\leftrightarrow$ PCA;
- distinguish denoising, sparse, and variational autoencoders;
- interpret the two VAE loss terms and explain the reparameterization trick.

:::def Keep this flow in mind
**Whole chapter in one line:**

$$\text{unlabeled data} \to \begin{cases}\text{discover groups} & \text{(clustering)}\\ \text{discover latent structure} & \text{(autoencoders)}\end{cases}$$
:::

## 6.2.8 Quick Reference

|{stack}
| Concept | Formula / rule | Remember |
|---|---|---|
| **Pipeline** | $\mathbf x\xrightarrow{E}\mathbf z\xrightarrow{G}\hat{\mathbf x}$,  $\hat{\mathbf x}\approx\mathbf x$ | input is its own target |
| **Under / overcomplete** | $k < d$ / $k\ge d$ | overcomplete needs regularization |
| **Reconstruction loss** | $\frac1n\sum_i\\vert \mathbf x_i - G(E(\mathbf x_i))\\vert _2^2$ | MSE, trained by backprop |
| **Linear AE** | $\hat{\mathbf x} = W_DW_E\mathbf x$; optimum spans PCA’s top-$k$ subspace | no more power than PCA |
| **PCA view** | $\mathbf z = U_k^T\mathbf x$,  $\hat{\mathbf x} = U_kU_k^T\mathbf x$ | Eckart–Young |
| **Denoising AE** | $\tilde{\mathbf x}\sim q_D(\tilde{\mathbf x}\mid\mathbf x)$; loss $\\vert \mathbf x - G(E(\tilde{\mathbf x}))\\vert ^2$ | target is the clean $\mathbf x$ |
| **Average activity** | $\hat\rho_j = \frac1N\sum_ih_j(\mathbf x_i)$ | per latent neuron |
| **Sparsity penalty** | $\rho\log\frac{\rho}{\hat\rho_j} + (1 - \rho)\log\frac{1 - \rho}{1 - \hat\rho_j}$ | 0 iff $\hat\rho_j = \rho$; KL(0.05$\\vert $0.20) $\approx$ 0.094 |
| **Sparse loss** | MSE $+\ \beta\sum_j\text{KL}(\rho\\vert \hat\rho_j)$ | $\rho$ target, $\beta$ strength |
| **VAE encoder** | $q_\phi(\mathbf z\mid\mathbf x) = \mathcal N(\boldsymbol\mu, \text{diag}(\boldsymbol\sigma^2))$; prior $\mathcal N(\mathbf 0, I)$ | outputs a distribution |
| **Negative ELBO** | $-\mathbb E_q[\log p_\theta(\mathbf x\mid\mathbf z)] + \text{KL}(q\\vert p)$ | reconstruction + regularization |
| **Gaussian KL** | $\frac12\sum_j(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1)$ | 0 at $\mu = 0$, $\sigma = 1$ |
| **Reparameterization** | $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0, I)$ | $\mu = 1, \sigma = 0.5, \epsilon = -0.4\Rightarrow z = 0.8$ |
| **Generation** | $\mathbf z\sim\mathcal N(\mathbf 0, I)\to$ decoder | why VAEs are generative |
