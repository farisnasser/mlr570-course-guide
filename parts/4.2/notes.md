:::plain
**The flow:** why neural networks $\to$ architecture & notation ($3\to4\to2$) $\to$ forward pass $\to$ why nonlinear activations $\to$ softmax $\to$ cross-entropy $\to$ softmax derivative $\to$ the $\mathbf o - \mathbf p$ cancellation $\to$ hidden activations $\to$ backpropagation stage by stage $\to$ mini-batches $\to$ optimizers $\to$ initialization $\to$ vanishing/exploding gradients $\to$ depth vs width $\to$ XOR $\to$ the full training loop.
:::

:::add Added note
**How to read this part.** The notation and scope follow the MLR570 Chapter 4 neural-network section and the in-class $3\to4\to2$ derivation. Running example: $3\to4\to2$ network, ReLU hidden activation (for the backprop derivation), softmax output, cross-entropy loss. Extra explanation is inserted wherever the lecture moved quickly: softmax, cross-entropy, the chain rule, backpropagation, and variance-based weight initialization.
:::

## 4.2.1 Why Neural Networks? The Bridge from Earlier Models

Before neural networks, the course has already seen two broad strategies.

- **Linear models:** perceptron, linear regression, linear SVM (§3.1, §3.2). These operate directly on the given features and can only represent linear relationships unless we transform the inputs.
- **Nonlinear models through engineered similarity/features:** polynomial mappings, kernels, RBFs (§3.3). These can create nonlinear behavior, but the useful representation is **still chosen by us** through a kernel or feature map.

A feedforward neural network takes a different approach:

$$\text{input } \mathbf x \;\longrightarrow\; \text{\textbf{learned} intermediate representations} \;\longrightarrow\; \text{output}$$

The representation itself is **learned from data** through weights, biases, and nonlinear activations. In §3.3 terms: the network learns its own feature map $\phi(\mathbf x)$ instead of us picking one.

:::add Lecture flow
The board began with the question: *Should we handcraft features before giving them to the neural network?* The answer is “it depends.” Handcrafting can help, but it can also **destroy information**. For example, replacing a student’s entire vector of grades by only the mean compresses many values into one number. Two students can have the same mean while having very different individual grades (the $A$ vs $B$ example from §1.2.2). A neural network is valuable because it can learn useful combinations of the original inputs instead of forcing us to commit to a handcrafted summary in advance.
:::

### What does “feedforward” mean?

A feedforward network passes information in **one direction**:

$$\text{input layer} \to \text{hidden layer(s)} \to \text{output layer}.$$

There is no feedback loop in the computational graph used for the ordinary forward pass. Each layer receives the previous layer’s activations, transforms them, and passes the result forward.

### The seven objects to keep track of

The professor organized the network around the following ideas.

1. **Depth:** how many trainable layers are stacked. In this course notation, the input layer is **not** counted; hidden layer(s) plus the output layer are counted.
2. **Width:** how many neurons are in a given layer.
3. **Weights:** learnable connection strengths between layers.
4. **Biases:** learnable offsets added at the destination neurons.
5. **Activation functions:** nonlinear functions applied after the affine transformation.
6. **Loss function:** a scalar measure of how wrong the prediction is.
7. **Gradients and an optimizer:** derivatives tell us how each parameter affects the loss; the optimizer uses them to update the parameters.

:::add Intuition
A neural network is not “magic.” It is a very large **composition of simple functions**. Training means choosing the weights and biases so that the composition maps inputs to useful outputs. Backpropagation is simply an efficient way to apply the chain rule (§1.3.4) through that composition.
:::

## 4.2.2 Architecture and Notation: the $3\to4\to2$ Running Example

We use the exact network shape that appears throughout the lecture:

$$3 \to 4 \to 2$$

There are three input features, one hidden layer with four neurons, and an output layer with two neurons. So the depth is 2 (hidden + output) and the widths are 4 and 2.

:::fig net-342
:::

:::def Notation
For layer $\ell$,

$$\mathbf z^{(\ell)} = W^{(\ell)}\mathbf a^{(\ell-1)} + \mathbf b^{(\ell)}, \qquad \mathbf a^{(\ell)} = f(\mathbf z^{(\ell)})$$

with $\mathbf a^{(0)} \equiv \mathbf x$. We use column vectors throughout. For the running example,

$$\mathbf x = \begin{bmatrix}x_1\\ x_2\\ x_3\end{bmatrix}\in\mathbb R^3, \quad W^{(1)}\in\mathbb R^{4\times3}, \quad \mathbf b^{(1)}\in\mathbb R^4, \quad W^{(2)}\in\mathbb R^{2\times4}, \quad \mathbf b^{(2)}\in\mathbb R^2.$$

The hidden activation is $\mathbf a^{(1)}\in\mathbb R^4$. The final output is denoted $\mathbf o = \mathbf a^{(2)}\in\mathbb R^2$.
:::

Parameter count: $W^{(1)}$ has $12$, $\mathbf b^{(1)}$ has $4$, $W^{(2)}$ has $8$, $\mathbf b^{(2)}$ has $2$, so $26$ trainable numbers in total.

### How to read the weight matrix

The first-layer matrix is

$$W^{(1)} = \begin{bmatrix} w^{(1)}_{11} & w^{(1)}_{12} & w^{(1)}_{13}\\ w^{(1)}_{21} & w^{(1)}_{22} & w^{(1)}_{23}\\ w^{(1)}_{31} & w^{(1)}_{32} & w^{(1)}_{33}\\ w^{(1)}_{41} & w^{(1)}_{42} & w^{(1)}_{43} \end{bmatrix}.$$

Because $W^{(1)}$ is $4\times3$:

- each **row** corresponds to one **destination** hidden neuron;
- each **column** corresponds to one **source** input feature.

Thus $w^{(1)}_{ij}$ means: weight **from input feature $x_j$ into hidden neuron $i$**. (Read the subscript as “to $i$, from $j$”.)

:::add Added clarification
The course PDF’s prose around the matrix reverses the words “row” and “column” in one sentence. The displayed matrix, its dimensions, and the component equations make the intended convention unambiguous: rows index destination neurons and columns index incoming features. These notes follow the equations and the whiteboard notation.
:::

Similarly,

$$W^{(2)} = \begin{bmatrix} w^{(2)}_{11} & w^{(2)}_{12} & w^{(2)}_{13} & w^{(2)}_{14}\\ w^{(2)}_{21} & w^{(2)}_{22} & w^{(2)}_{23} & w^{(2)}_{24} \end{bmatrix}\in\mathbb R^{2\times4}.$$

Each row creates one output pre-activation from the four hidden activations.

### What does the bias do?

For one neuron,

$$z = \mathbf w^T\mathbf x + b.$$

The weights determine how strongly each input contributes. The bias **shifts** the neuron’s response before the activation is applied. Geometrically, it plays the same role as the intercept in linear regression or the offset $b$ in a separating hyperplane (§3.1.2): without a bias, the neuron’s threshold is unnecessarily tied to the origin.

## 4.2.3 The Forward Pass, One Layer at a Time

### Hidden layer: affine transformation

The hidden pre-activation vector is

$$\boxed{\mathbf z^{(1)} = W^{(1)}\mathbf x + \mathbf b^{(1)}}$$

Dimension check:

$$(4\times3)(3\times1) + (4\times1) = (4\times1).$$

Component-wise,

$$\begin{aligned} z^{(1)}_1 &= w^{(1)}_{11}x_1 + w^{(1)}_{12}x_2 + w^{(1)}_{13}x_3 + b^{(1)}_1,\\ z^{(1)}_2 &= w^{(1)}_{21}x_1 + w^{(1)}_{22}x_2 + w^{(1)}_{23}x_3 + b^{(1)}_2,\\ z^{(1)}_3 &= w^{(1)}_{31}x_1 + w^{(1)}_{32}x_2 + w^{(1)}_{33}x_3 + b^{(1)}_3,\\ z^{(1)}_4 &= w^{(1)}_{41}x_1 + w^{(1)}_{42}x_2 + w^{(1)}_{43}x_3 + b^{(1)}_4. \end{aligned}$$

Each row is one neuron doing a dot product $\mathbf w_i^T\mathbf x + b_i$ — exactly a perceptron score. Then apply the hidden activation **element-wise**:

$$\mathbf a^{(1)} = f(\mathbf z^{(1)}) \qquad\text{so}\qquad a^{(1)}_j = f(z^{(1)}_j), \quad j = 1,\dots,4.$$

### Output layer

The hidden activations become the input to the output layer:

$$\boxed{\mathbf z^{(2)} = W^{(2)}\mathbf a^{(1)} + \mathbf b^{(2)}}$$

Component-wise,

$$\begin{aligned} z^{(2)}_1 &= w^{(2)}_{11}a^{(1)}_1 + w^{(2)}_{12}a^{(1)}_2 + w^{(2)}_{13}a^{(1)}_3 + w^{(2)}_{14}a^{(1)}_4 + b^{(2)}_1,\\ z^{(2)}_2 &= w^{(2)}_{21}a^{(1)}_1 + w^{(2)}_{22}a^{(1)}_2 + w^{(2)}_{23}a^{(1)}_3 + w^{(2)}_{24}a^{(1)}_4 + b^{(2)}_2. \end{aligned}$$

The output activation $g$ is task-dependent:

$$\boxed{\mathbf o = \mathbf a^{(2)} = g(\mathbf z^{(2)})}$$

For two-way classification in the running derivation, $g$ is softmax.

### End-to-end mapping

The whole network is

$$\boxed{\mathbf o = g\Big(W^{(2)}f\big(W^{(1)}\mathbf x + \mathbf b^{(1)}\big) + \mathbf b^{(2)}\Big)}$$

This one line contains the entire forward pass.

:::ex Forward pass with numbers (a tiny $2\to2\to2$ version)
$\mathbf x = \begin{bmatrix}1\\ 2\end{bmatrix}$,  $W^{(1)} = \begin{bmatrix}1 & -1\\ 0.5 & 1\end{bmatrix}$,  $\mathbf b^{(1)} = \begin{bmatrix}0\\ -1\end{bmatrix}$,  ReLU hidden.

$$\mathbf z^{(1)} = \begin{bmatrix}1 - 2 + 0\\ 0.5 + 2 - 1\end{bmatrix} = \begin{bmatrix}-1\\ 1.5\end{bmatrix} \qquad\Rightarrow\qquad \mathbf a^{(1)} = \text{ReLU}(\mathbf z^{(1)}) = \begin{bmatrix}0\\ 1.5\end{bmatrix}.$$

Then with $W^{(2)} = \begin{bmatrix}1 & 1\\ -1 & 0\end{bmatrix}$, $\mathbf b^{(2)} = \begin{bmatrix}0.5\\ 0\end{bmatrix}$:

$$\mathbf z^{(2)} = \begin{bmatrix}0 + 1.5 + 0.5\\ 0 + 0 + 0\end{bmatrix} = \begin{bmatrix}2\\ 0\end{bmatrix} \qquad\Rightarrow\qquad \mathbf o = \text{softmax}(\mathbf z^{(2)}) \approx \begin{bmatrix}0.881\\ 0.119\end{bmatrix}.$$

Hidden neuron 1 was negative, so ReLU switched it off: it contributes nothing to the output.
:::

## 4.2.4 Why We Need Nonlinear Activation Functions

This was an important whiteboard step. Suppose we remove the nonlinear activation and simply feed one affine layer into another:

$$\mathbf z^{(1)} = W^{(1)}\mathbf x + \mathbf b^{(1)}, \qquad \mathbf z^{(2)} = W^{(2)}\mathbf z^{(1)} + \mathbf b^{(2)}.$$

Substitute the first equation into the second:

$$\begin{aligned}\mathbf z^{(2)} &= W^{(2)}\big(W^{(1)}\mathbf x + \mathbf b^{(1)}\big) + \mathbf b^{(2)}\\ &= W^{(2)}W^{(1)}\mathbf x + W^{(2)}\mathbf b^{(1)} + \mathbf b^{(2)}.\end{aligned}$$

Define

$$A = W^{(2)}W^{(1)}, \qquad \mathbf c = W^{(2)}\mathbf b^{(1)} + \mathbf b^{(2)}.$$

Then

$$\boxed{\mathbf z^{(2)} = A\mathbf x + \mathbf c}$$

That is still only **one** affine transformation. (Multiplying matrices is chaining transformations, §1.1.1: two linear maps in a row are just one linear map.)

:::add Intuition
Stacking linear/affine layers does not create a nonlinear model. **Ten linear layers can collapse into one linear layer.** The activation function is what stops this collapse and gives depth a reason to exist.
:::

## 4.2.5 Output Layers and Loss Functions

The hidden layers learn a representation. The output layer must convert that representation into the kind of object required by the task.

| Task | Output activation | Typical loss |
|---|---|---|
| **Binary classification** | sigmoid (1 output) or 2-way softmax | binary/categorical cross-entropy |
| **Multiclass classification** | $k$-way softmax | cross-entropy |
| **Regression** | identity $g(z) = z$ | mean squared error |

### Logits

The entries of $\mathbf z^{(2)}$ before softmax are called **logits**. They are raw class scores, not yet probabilities. A logit can be any real number and the logits do not need to sum to one.

### Softmax: from logits to probabilities

For $K$ classes,

:::def Softmax
$$o_i = \frac{e^{z_i}}{\sum_{j=1}^Ke^{z_j}}, \qquad i = 1,\dots,K.$$

Every $o_i > 0$, and $\sum_io_i = 1$. Thus $\mathbf o$ is a valid probability distribution over classes (a PMF, §1.2.1).
:::

For the lecture’s two-output network,

$$o_1 = \frac{e^{z^{(2)}_1}}{e^{z^{(2)}_1} + e^{z^{(2)}_2}}, \qquad o_2 = \frac{e^{z^{(2)}_2}}{e^{z^{(2)}_1} + e^{z^{(2)}_2}}.$$

:::add Added clarification
**Why exponentials?** Exponentials make every score positive, preserve the ordering of logits, and are smooth for gradient-based learning. Dividing by their sum converts those positive scores into probabilities. The exact numerical value of a logit is less important than how it **compares** with the other logits: adding the same constant to every logit changes nothing, because $e^{z_i + c} = e^ce^{z_i}$ and the $e^c$ cancels top and bottom.
:::

Dividing $o_1$ top and bottom by $e^{z_1}$ gives $o_1 = \dfrac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)$: two-way softmax **is** a sigmoid of the logit difference. That’s why the table above lists the two as interchangeable for binary classification.

### A quick numerical softmax example

Take logits $\mathbf z = \begin{bmatrix}2\\ 1\end{bmatrix}$. Then

$$o_1 = \frac{e^2}{e^2 + e^1} \approx 0.731, \qquad o_2 \approx 0.269.$$

The first class had the larger raw score, so it receives the larger probability.

## 4.2.6 Entropy, Cross-Entropy, and Why They Become a Loss

You already encountered entropy in decision trees (§4.1.5). The neural-network use is related but not identical.

### Entropy: uncertainty of one distribution

For a discrete probability distribution $\mathbf p = (p_1, \dots, p_K)$,

$$H(\mathbf p) = -\sum_{i=1}^Kp_i\log p_i.$$

Entropy measures how uncertain the distribution itself is. A balanced distribution has higher entropy than a nearly certain distribution.

### Cross-entropy: using one distribution to score another

Suppose $\mathbf p$ is the true target distribution and $\mathbf o$ is the model’s predicted distribution. The cross-entropy is

:::def Cross-entropy
$$H(\mathbf p, \mathbf o) = -\sum_{i=1}^Kp_i\log o_i$$
:::

In supervised classification, $\mathbf p$ is usually **one-hot** (§2.1.5). For class 1 in a two-class problem, $\mathbf p = \begin{bmatrix}1\\ 0\end{bmatrix}$. Then

$$L_{\text{CE}} = -1\log o_1 - 0\log o_2 = -\log o_1.$$

So the loss depends **only on the probability assigned to the true class**.

:::add Intuition
Cross-entropy is a **“surprise” penalty**. If the true class receives probability 0.9, the loss is small: $-\ln(0.9)\approx0.105$. If the true class receives probability 0.1, the loss is much larger: $-\ln(0.1)\approx2.303$. A **confident wrong** prediction is punished heavily.
:::

:::fig ce-curve
:::

For a one-output sigmoid formulation with target $y\in\{0,1\}$ and prediction $\hat y\in(0,1)$, the same idea is often written

$$L_{\text{BCE}} = -\big[y\log\hat y + (1 - y)\log(1 - \hat y)\big].$$

(It is just cross-entropy with $\mathbf p = (y, 1-y)$ and $\mathbf o = (\hat y, 1 - \hat y)$.) The lecture’s main backprop derivation uses the two-output softmax form, so that is the notation used below.

### Regression: MSE instead of cross-entropy

For continuous outputs, we usually use the identity activation and

$$L_{\text{MSE}} = \frac12\|\mathbf o - \mathbf y\|_2^2 = \frac12\sum_j(o_j - y_j)^2.$$

The factor $\frac12$ is convenient because it cancels the 2 produced by differentiation: $\partial L/\partial\mathbf o = \mathbf o - \mathbf y$. (Same MSE as §2.3.8 and the OLS loss from §3.2.1, just per sample.)

## 4.2.7 The Softmax Derivative in Full Detail

This is where the lecture began the backprop derivation. Let

$$S = \sum_{j=1}^Ke^{z_j}, \qquad o_k = \frac{e^{z_k}}{S}.$$

We want $\dfrac{\partial o_k}{\partial z_t}$. Every $o_k$ depends on every $z_t$ (through $S$), so this is a full $K\times K$ Jacobian (§1.3.3). There are two cases.

### Case 1: $k = t$

Using the quotient rule (§1.3.1), with $\partial S/\partial z_k = e^{z_k}$:

$$\begin{aligned}\frac{\partial o_k}{\partial z_k} &= \frac{e^{z_k}S - e^{z_k}e^{z_k}}{S^2}\\ &= \frac{e^{z_k}}{S}\Big(1 - \frac{e^{z_k}}{S}\Big)\\ &= \boxed{o_k(1 - o_k)}\end{aligned}$$

### Case 2: $k \ne t$

The numerator $e^{z_k}$ does not depend on $z_t$, but the denominator does:

$$\begin{aligned}\frac{\partial o_k}{\partial z_t} &= -\frac{e^{z_k}e^{z_t}}{S^2}\\ &= -\frac{e^{z_k}}{S}\frac{e^{z_t}}{S}\\ &= \boxed{-o_ko_t}\end{aligned}$$

These two cases combine elegantly using the **Kronecker delta** $\delta_{kt}$:

:::def Softmax Jacobian
$$\frac{\partial o_k}{\partial z_t} = o_k(\delta_{kt} - o_t)$$

Here $\delta_{kt} = 1$ if $k = t$ and $0$ otherwise. In matrix form: $J = \text{diag}(\mathbf o) - \mathbf o\mathbf o^T$.
:::

:::ex With the softmax example $\mathbf o = (0.731,\ 0.269)$
$$J = \begin{bmatrix}0.731(1 - 0.731) & -0.731(0.269)\\ -0.269(0.731) & 0.269(1 - 0.269)\end{bmatrix} = \begin{bmatrix}0.197 & -0.197\\ -0.197 & 0.197\end{bmatrix}.$$

Each column sums to 0: pushing one probability up must push the others down by the same total, because they always sum to 1.
:::

## 4.2.8 The Key Cancellation: Softmax + Cross-Entropy

Now let

$$L = -\sum_{k=1}^Kp_k\log o_k.$$

We want the derivative with respect to output logit $z_t$.

### Route A: chain rule through the softmax Jacobian

First,

$$\frac{\partial L}{\partial o_k} = -\frac{p_k}{o_k}.$$

Because **every** $o_k$ depends on $z_t$, sum over all paths (total derivative, §1.3.4):

$$\begin{aligned}\frac{\partial L}{\partial z_t} &= \sum_{k=1}^K\frac{\partial L}{\partial o_k}\frac{\partial o_k}{\partial z_t}\\ &= \sum_{k=1}^K\Big(-\frac{p_k}{o_k}\Big)o_k(\delta_{kt} - o_t)\\ &= -\sum_{k=1}^Kp_k(\delta_{kt} - o_t)\\ &= -p_t + o_t\sum_{k=1}^Kp_k.\end{aligned}$$

(The $\delta_{kt}$ keeps only the $k = t$ term of the first part.) Since the target probabilities sum to one, $\sum_kp_k = 1$, so

$$\boxed{\frac{\partial L}{\partial z_t} = o_t - p_t}$$

### Route B: the compact log-softmax derivation

Start from

$$o_i = \frac{e^{z_i}}{\sum_je^{z_j}}.$$

Then

$$\log o_i = z_i - \log\Big(\sum_je^{z_j}\Big).$$

Substitute into cross-entropy:

$$\begin{aligned}L &= -\sum_ip_i\Big(z_i - \log\sum_je^{z_j}\Big)\\ &= -\sum_ip_iz_i + \Big(\sum_ip_i\Big)\log\Big(\sum_je^{z_j}\Big)\\ &= -\sum_ip_iz_i + \log\Big(\sum_je^{z_j}\Big).\end{aligned}$$

Differentiate with respect to $z_t$:

$$\frac{\partial L}{\partial z_t} = -p_t + \frac{e^{z_t}}{\sum_je^{z_j}} = o_t - p_t.$$

:::def Core mathematical result
For softmax output plus cross-entropy loss,

$$\boldsymbol\delta^{(2)} \equiv \frac{\partial L}{\partial\mathbf z^{(2)}} = \mathbf o - \mathbf p.$$

This is the central simplification that makes the rest of the backprop equations compact.
:::

:::ex With numbers
Logits $\mathbf z = (2, 1)$, so $\mathbf o = (0.731,\ 0.269)$; true class is class 1, $\mathbf p = (1, 0)$.

$$\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p = \begin{bmatrix}0.731 - 1\\ 0.269 - 0\end{bmatrix} = \begin{bmatrix}-0.269\\ 0.269\end{bmatrix}.$$

Gradient descent moves *against* the gradient: $z_1$ goes up, $z_2$ goes down, so $o_1$ rises toward 1. Exactly what we want.
:::

:::viz softmax | Drag the logits. Watch $\mathbf o$, the loss and $\boldsymbol\delta=\mathbf o-\mathbf p$; the gradient step moves $\mathbf z$ against $\boldsymbol\delta$.
:::

The same clean form appears for regression: identity output with $\frac12$MSE gives $\partial L/\partial\mathbf z = \mathbf o - \mathbf y$. In both cases the output error is just **prediction minus target**, like the residual in OLS (§3.2.2).

## 4.2.9 Activation Functions for Hidden Layers

The board summarized four desirable properties:

1. nonlinear;
2. differentiable or almost everywhere differentiable;
3. useful gradients (not constantly vanishing or exploding);
4. computationally efficient.

### Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma(z)\in(0,1).$$

Differentiate:

$$\begin{aligned}\sigma'(z) &= \frac{e^{-z}}{(1 + e^{-z})^2}\\ &= \frac{1}{1 + e^{-z}}\Big(1 - \frac{1}{1 + e^{-z}}\Big)\\ &= \boxed{\sigma(z)(1 - \sigma(z))}\end{aligned}$$

(The middle step uses $\frac{e^{-z}}{1 + e^{-z}} = 1 - \frac{1}{1 + e^{-z}}$.) Its largest value is $\sigma'(0) = 0.25$. For very large positive or negative $z$, the derivative becomes close to zero. This is the **saturation / vanishing-gradient** problem.

### Hyperbolic tangent

$$\tanh z = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \qquad \tanh z\in(-1,1).$$

Its derivative is

$$\boxed{\frac{d}{dz}\tanh z = 1 - \tanh^2z}$$

It is **zero-centered**, but it still saturates for large $|z|$. (In fact $\tanh z = 2\sigma(2z) - 1$: a stretched, shifted sigmoid.)

### ReLU

$$\text{ReLU}(z) = \max(0, z) = \begin{cases}0, & z \le 0,\\ z, & z > 0.\end{cases}$$

A standard derivative convention is

$$\boxed{\text{ReLU}'(z) = \begin{cases}0, & z \le 0,\\ 1, & z > 0.\end{cases}}$$

ReLU is fast and has a strong gradient for positive inputs, but a unit that stays on the negative side can receive zero gradient repeatedly (**dying ReLU**).

### Leaky ReLU and PReLU

Leaky ReLU introduces a small negative-side slope:

$$f(z) = \begin{cases}\alpha z, & z \le 0,\\ z, & z > 0,\end{cases} \qquad 0 < \alpha \ll 1.$$

If $\alpha$ is fixed, it is **Leaky ReLU**. If $\alpha$ is learned during training, it is **PReLU**.

| Activation | Range | Derivative | Main issue / benefit |
|---|---|---|---|
| **Sigmoid** | $(0,1)$ | $\sigma(1 - \sigma)$ | smooth, but saturates and is not zero-centered |
| **tanh** | $(-1,1)$ | $1 - \tanh^2$ | zero-centered, still saturates |
| **ReLU** | $[0,\infty)$ | 0 or 1 | efficient, sparse; can die |
| **Leaky ReLU** | $(-\infty,\infty)$ | $\alpha$ or 1 | keeps a gradient on negative side |

:::fig activations
:::

:::cap
Left: the activations. Right: their derivatives. Sigmoid/tanh derivatives die off at both ends (saturation); ReLU keeps a derivative of exactly 1 on its active side.
:::

:::viz activations-viz | Pick an activation and drag $z$. On the right, the factor $\lvert w\,f'(z)\rvert$ multiplied over $n$ layers, on a log scale.
:::

## 4.2.10 Backpropagation: Follow the Computational Graph

:::add Intuition
Backpropagation is easiest to understand if we stop thinking of it as a collection of formulas and instead **follow the computational graph**. Every quantity in the forward pass is connected to the next one. To differentiate the loss with respect to a parameter, trace the path from that parameter to the loss, differentiate each link, and multiply along the path. If there are multiple paths, add their contributions (§1.3.4).
:::

### What are we actually trying to find?

For one training example, the forward computation is

$$\mathbf x \longrightarrow \mathbf z^{(1)} \longrightarrow \mathbf a^{(1)} \longrightarrow \mathbf z^{(2)} \longrightarrow \mathbf a^{(2)} = \mathbf o \longrightarrow L$$

with

$$\begin{gathered} \mathbf z^{(1)} = W^{(1)}\mathbf x + \mathbf b^{(1)}, \quad \mathbf a^{(1)} = f(\mathbf z^{(1)}), \quad \mathbf z^{(2)} = W^{(2)}\mathbf a^{(1)} + \mathbf b^{(2)},\\ \mathbf o = \text{softmax}(\mathbf z^{(2)}), \quad L = -\sum_{k=1}^2p_k\log o_k. \end{gathered}$$

The learnable parameters are $W^{(1)}, \mathbf b^{(1)}, W^{(2)}, \mathbf b^{(2)}$. Training therefore requires the four gradients

$$\nabla_{W^{(1)}}L, \qquad \nabla_{\mathbf b^{(1)}}L, \qquad \nabla_{W^{(2)}}L, \qquad \nabla_{\mathbf b^{(2)}}L.$$

The forward pass goes left-to-right. Backpropagation computes these derivatives by moving **right-to-left**.

### The computational graph for the running $3\to4\to2$ network

:::fig comp-graph
:::

:::add Added clarification
This diagram fixes the apparent “jump” in the earlier presentation. When we later write

$$\boldsymbol\delta^{(2)} = \frac{\partial L}{\partial\mathbf z^{(2)}} = \mathbf o - \mathbf p,$$

we have **already** differentiated through the output activation $\mathbf a^{(2)} = \mathbf o = \text{softmax}(\mathbf z^{(2)})$ and through the cross-entropy loss. The activation was not skipped; those links were compressed into the single quantity $\boldsymbol\delta^{(2)}$.
:::

### The rule for reading the graph

Suppose a parameter $w$ influences $L$ through

$$w \longrightarrow u \longrightarrow v \longrightarrow L.$$

Then

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial v}\,\frac{\partial v}{\partial u}\,\frac{\partial u}{\partial w}.$$

If $u$ influences the loss through several branches, **add** the derivatives of all branches. This is exactly why sums appear when a hidden activation feeds several output neurons.

### Stage A: first solve the output end of the graph

Before differentiating any weight, start at the loss and move backward through the output activation:

$$L \longleftarrow \mathbf o = \mathbf a^{(2)} \longleftarrow \mathbf z^{(2)}.$$

We already derived the softmax–cross-entropy result in full: $\dfrac{\partial L}{\partial z^{(2)}_t} = o_t - p_t$. Stacking the two output coordinates gives

$$\boxed{\boldsymbol\delta^{(2)} \equiv \frac{\partial L}{\partial\mathbf z^{(2)}} = \mathbf o - \mathbf p \in\mathbb R^{2\times1}}$$

So $\boldsymbol\delta^{(2)}$ is not a new mysterious object. It is simply the derivative of the loss with respect to the output-layer pre-activations.

**What was compressed inside $\boldsymbol\delta^{(2)}$?** For one coordinate $z^{(2)}_i$, the complete chain is

$$\frac{\partial L}{\partial z^{(2)}_i} = \sum_{k=1}^2\underbrace{\frac{\partial L}{\partial o_k}}_{\text{cross-entropy}}\underbrace{\frac{\partial o_k}{\partial z^{(2)}_i}}_{\text{softmax}} = \delta^{(2)}_i.$$

The sum is necessary because changing one logit $z^{(2)}_i$ changes **both** softmax probabilities.

### Stage B: now find the gradient with respect to $W^{(2)}$

Now choose one specific output-layer weight $w^{(2)}_{ij}$.

:::def Notation
For $W^{(2)}\in\mathbb R^{2\times4}$:  $i\in\{1,2\}$ tells us which **output** neuron receives the connection; $j\in\{1,2,3,4\}$ tells us which **hidden** activation sends the connection. Thus $w^{(2)}_{ij}$ is the weight from hidden neuron $j$ to output neuron $i$.
:::

The relevant path is

$$w^{(2)}_{ij} \longrightarrow z^{(2)}_i \longrightarrow \underbrace{o_1, o_2}_{\text{softmax}} \longrightarrow L.$$

The output pre-activation is

$$z^{(2)}_i = \sum_{j=1}^4w^{(2)}_{ij}a^{(1)}_j + b^{(2)}_i.$$

The upper limit is 4 because the hidden layer contains four neurons. Differentiating the local link gives

$$\frac{\partial z^{(2)}_i}{\partial w^{(2)}_{ij}} = a^{(1)}_j.$$

Now write the full chain before compressing anything:

$$\begin{aligned}\frac{\partial L}{\partial w^{(2)}_{ij}} &= \sum_{k=1}^2\frac{\partial L}{\partial o_k}\frac{\partial o_k}{\partial z^{(2)}_i}\frac{\partial z^{(2)}_i}{\partial w^{(2)}_{ij}}\\ &= \Big[\sum_{k=1}^2\frac{\partial L}{\partial o_k}\frac{\partial o_k}{\partial z^{(2)}_i}\Big]a^{(1)}_j\\ &= \underbrace{\frac{\partial L}{\partial z^{(2)}_i}}_{\delta^{(2)}_i}a^{(1)}_j.\end{aligned}$$

Therefore

$$\boxed{\frac{\partial L}{\partial w^{(2)}_{ij}} = \delta^{(2)}_i\,a^{(1)}_j}$$

This is the exact path shown by the computational graph: loss $\to$ output activation $\to$ output pre-activation $\to$ weight.

**Stack all output-layer weights.** Every entry has the pattern “output error $\times$ incoming activation,” so

$$\boxed{\nabla_{W^{(2)}}L = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T \in\mathbb R^{2\times4}}$$

The dimensions explain the outer product (a rank-one matrix, §1.1.4):

$$(2\times1)(1\times4) = 2\times4,$$

which matches $W^{(2)}$ exactly. A gradient always has the same shape as the parameter it belongs to — that’s the quickest check (§1.3.3).

:::add Intuition
$\delta^{(2)}_ia^{(1)}_j$ says: a weight gets blamed in proportion to **how wrong its destination was** times **how active its source was**. If hidden neuron $j$ was off ($a^{(1)}_j = 0$), none of its outgoing weights change this step — they had no effect on this prediction.
:::

### Stage C: do the output-layer bias separately

The bias $b^{(2)}_i$ enters the same pre-activation directly:

$$z^{(2)}_i = \sum_{j=1}^4w^{(2)}_{ij}a^{(1)}_j + b^{(2)}_i \qquad\Rightarrow\qquad \frac{\partial z^{(2)}_i}{\partial b^{(2)}_i} = 1.$$

The path is $b^{(2)}_i \to z^{(2)}_i \to \mathbf o \to L$, and therefore

$$\frac{\partial L}{\partial b^{(2)}_i} = \frac{\partial L}{\partial z^{(2)}_i}\frac{\partial z^{(2)}_i}{\partial b^{(2)}_i} = \delta^{(2)}_i.$$

Hence

$$\boxed{\nabla_{\mathbf b^{(2)}}L = \boldsymbol\delta^{(2)}}$$

We differentiate with respect to $\mathbf b^{(2)}$ because the biases are trainable parameters just like the weights. (A bias is a weight whose input is always 1.)

### Stage D: move the error from $\mathbf z^{(2)}$ back to $\mathbf a^{(1)}$

We have finished the output parameters. To reach the first layer, the next variable on the backward path is the hidden activation $\mathbf a^{(1)}$:

$$L \longleftarrow \mathbf z^{(2)} \longleftarrow \mathbf a^{(1)}.$$

Take one hidden activation $a^{(1)}_j$. It feeds **both** output neurons:

$$z^{(2)}_1 = \cdots + w^{(2)}_{1j}a^{(1)}_j + \cdots, \qquad z^{(2)}_2 = \cdots + w^{(2)}_{2j}a^{(1)}_j + \cdots.$$

Therefore there are two paths from $a^{(1)}_j$ to the loss, and their contributions must be added:

$$\frac{\partial L}{\partial a^{(1)}_j} = \sum_{i=1}^2\frac{\partial L}{\partial z^{(2)}_i}\frac{\partial z^{(2)}_i}{\partial a^{(1)}_j} = \sum_{i=1}^2\delta^{(2)}_iw^{(2)}_{ij}.$$

In vector form,

$$\boxed{\frac{\partial L}{\partial\mathbf a^{(1)}} = (W^{(2)})^T\boldsymbol\delta^{(2)} \in\mathbb R^{4\times1}}$$

:::add Intuition
**Why the transpose?** Forward propagation uses $W^{(2)}$ to map a 4-dimensional hidden vector into 2 output logits. Backpropagation must send a 2-dimensional error signal back to four hidden units. The transpose reverses that linear map:

$$(4\times2)(2\times1) = (4\times1).$$

(Same reason the OLS gradient is $X^T(\mathbf y - X\boldsymbol\beta)$, §3.2.2: $X^T$ carries an output-space error back to parameter space.)
:::

### Stage E: now pass through the hidden activation

This is the hidden-layer activation step that must not be skipped. The forward relation was

$$a^{(1)}_j = f(z^{(1)}_j).$$

So the backward path is $L \leftarrow a^{(1)}_j \leftarrow z^{(1)}_j$. By the chain rule,

$$\frac{\partial L}{\partial z^{(1)}_j} = \frac{\partial L}{\partial a^{(1)}_j}\frac{\partial a^{(1)}_j}{\partial z^{(1)}_j} = \Big(\sum_{i=1}^2w^{(2)}_{ij}\delta^{(2)}_i\Big)f'(z^{(1)}_j).$$

Define

$$\delta^{(1)}_j \equiv \frac{\partial L}{\partial z^{(1)}_j}.$$

For all four hidden neurons,

$$\boxed{\boldsymbol\delta^{(1)} = (W^{(2)})^T\boldsymbol\delta^{(2)} \odot f'(\mathbf z^{(1)}) \in\mathbb R^{4\times1}}$$

The symbol $\odot$ means **element-wise** multiplication. It is element-wise because $f$ acts on each neuron separately, so its Jacobian is diagonal (§1.3.3), and multiplying by a diagonal matrix is the same as multiplying entry by entry.

For ReLU,

$$f'(z^{(1)}_j) = \begin{cases}1, & z^{(1)}_j > 0,\\ 0, & z^{(1)}_j \le 0.\end{cases}$$

So the derivative acts like a **gate**. A hidden neuron that was inactive on the forward pass blocks the backward signal.

:::add Added clarification
There are **two** activation derivatives in the complete network, but they appear at different moments:

- The **output** activation is softmax. Its derivative was combined with cross-entropy earlier to produce $\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p$.
- The **hidden** activation is ReLU. Its derivative appears here explicitly as $f'(\mathbf z^{(1)})$ when we move from $\mathbf a^{(1)}$ back to $\mathbf z^{(1)}$.

This is why the original compact derivation could look as if one activation had been skipped even though mathematically it had already been included.
:::

### Stage F: finally reach $W^{(1)}$ and $\mathbf b^{(1)}$

Now the backward path has reached $\mathbf z^{(1)}$. The last step is exactly analogous to the output layer. For one first-layer weight,

$$z^{(1)}_i = \sum_{j=1}^3w^{(1)}_{ij}x_j + b^{(1)}_i \qquad\Rightarrow\qquad \frac{\partial z^{(1)}_i}{\partial w^{(1)}_{ij}} = x_j.$$

Therefore

$$\frac{\partial L}{\partial w^{(1)}_{ij}} = \frac{\partial L}{\partial z^{(1)}_i}\frac{\partial z^{(1)}_i}{\partial w^{(1)}_{ij}} = \delta^{(1)}_ix_j.$$

Stacking all entries gives

$$\boxed{\nabla_{W^{(1)}}L = \boldsymbol\delta^{(1)}\mathbf x^T \in\mathbb R^{4\times3}} \qquad\qquad \boxed{\nabla_{\mathbf b^{(1)}}L = \boldsymbol\delta^{(1)}}$$

Same pattern as Stage B: (error at the destination) $\times$ (input arriving from the source)$^T$.

### One first-layer weight: the entire path written without shortcuts

Choose $w^{(1)}_{jk}$, the weight from input $x_k$ into hidden neuron $j$. Its complete backward path is

$$w^{(1)}_{jk} \to z^{(1)}_j \to a^{(1)}_j \to z^{(2)}_1, z^{(2)}_2 \to \mathbf o \to L.$$

Therefore

$$\begin{aligned}\frac{\partial L}{\partial w^{(1)}_{jk}} &= \sum_{i=1}^2\Big[\frac{\partial L}{\partial z^{(2)}_i}\frac{\partial z^{(2)}_i}{\partial a^{(1)}_j}\frac{\partial a^{(1)}_j}{\partial z^{(1)}_j}\frac{\partial z^{(1)}_j}{\partial w^{(1)}_{jk}}\Big]\\ &= \sum_{i=1}^2\Big[\delta^{(2)}_iw^{(2)}_{ij}\,f'(z^{(1)}_j)\,x_k\Big]\\ &= \Big[\sum_{i=1}^2w^{(2)}_{ij}\delta^{(2)}_i\Big]f'(z^{(1)}_j)\,x_k.\end{aligned}$$

That long scalar chain is exactly what the compact matrix formula $\nabla_{W^{(1)}}L = \boldsymbol\delta^{(1)}\mathbf x^T$ is hiding.

:::ex Backward pass with numbers (continuing the $2\to2\to2$ example)
Forward gave $\mathbf z^{(1)} = (-1,\ 1.5)$, $\mathbf a^{(1)} = (0,\ 1.5)$, $\mathbf o = (0.881,\ 0.119)$. Say the true class is class 2: $\mathbf p = (0, 1)$.

**Stage A:**  $\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p = (0.881,\ -0.881)$.

**Stage B:**  $\nabla_{W^{(2)}}L = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T = \begin{bmatrix}0.881\\ -0.881\end{bmatrix}\begin{bmatrix}0 & 1.5\end{bmatrix} = \begin{bmatrix}0 & 1.321\\ 0 & -1.321\end{bmatrix}$.  The first column is 0: hidden neuron 1 was off.

**Stage D:**  $(W^{(2)})^T\boldsymbol\delta^{(2)} = \begin{bmatrix}1 & -1\\ 1 & 0\end{bmatrix}\begin{bmatrix}0.881\\ -0.881\end{bmatrix} = \begin{bmatrix}1.762\\ 0.881\end{bmatrix}$.

**Stage E:**  $f'(\mathbf z^{(1)}) = (0,\ 1)$, so $\boldsymbol\delta^{(1)} = (1.762 \cdot 0,\ 0.881 \cdot 1) = (0,\ 0.881)$. The ReLU gate blocked neuron 1.

**Stage F:**  $\nabla_{W^{(1)}}L = \boldsymbol\delta^{(1)}\mathbf x^T = \begin{bmatrix}0\\ 0.881\end{bmatrix}\begin{bmatrix}1 & 2\end{bmatrix} = \begin{bmatrix}0 & 0\\ 0.881 & 1.762\end{bmatrix}$.

Every gradient has the same shape as its parameter. Neuron 1 gets no update at all on this example — the dying-ReLU effect in miniature.
:::

:::viz backprop | Step through the stages; every number is computed from the weights. “SGD step” applies all four gradients and runs the pass again.
:::

### Backpropagation as a repeatable recipe

The cleanest way to perform the derivation is to ask the same question at every node:

1. What quantity am I trying to differentiate?
2. What is the next variable on the path from this quantity to the loss?
3. What is the local derivative of that link?
4. Multiply by the derivative already arriving from the right.
5. If several paths leave the variable, sum their contributions.

For this network the backward order is

$$L \to \mathbf o \to \mathbf z^{(2)} \to \{W^{(2)}, \mathbf b^{(2)}, \mathbf a^{(1)}\} \to \mathbf z^{(1)} \to \{W^{(1)}, \mathbf b^{(1)}\}.$$

:::def Core mathematical result
For the $3\to4\to2$ network,

$$\begin{aligned} \textbf{Forward:}\quad & \mathbf z^{(1)} = W^{(1)}\mathbf x + \mathbf b^{(1)}, \quad \mathbf a^{(1)} = f(\mathbf z^{(1)}),\\ & \mathbf z^{(2)} = W^{(2)}\mathbf a^{(1)} + \mathbf b^{(2)}, \quad \mathbf o = \text{softmax}(\mathbf z^{(2)}).\\[4pt] \textbf{Backward:}\quad & \boldsymbol\delta^{(2)} = \frac{\partial L}{\partial\mathbf z^{(2)}} = \mathbf o - \mathbf p,\\ & \nabla_{W^{(2)}}L = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T, \qquad \nabla_{\mathbf b^{(2)}}L = \boldsymbol\delta^{(2)},\\ & \frac{\partial L}{\partial\mathbf a^{(1)}} = (W^{(2)})^T\boldsymbol\delta^{(2)},\\ & \boldsymbol\delta^{(1)} = \frac{\partial L}{\partial\mathbf z^{(1)}} = (W^{(2)})^T\boldsymbol\delta^{(2)} \odot f'(\mathbf z^{(1)}),\\ & \nabla_{W^{(1)}}L = \boldsymbol\delta^{(1)}\mathbf x^T, \qquad \nabla_{\mathbf b^{(1)}}L = \boldsymbol\delta^{(1)}. \end{aligned}$$
:::

## 4.2.11 What Backpropagation Actually Gives Us

Backpropagation gives the **gradient** of the loss with respect to every trainable parameter. It does **not** by itself update the parameters. The optimizer performs the update. For vanilla gradient descent / SGD (§1.3.6),

$$\boxed{W^{(\ell)} \leftarrow W^{(\ell)} - \eta\nabla_{W^{(\ell)}}L, \qquad \mathbf b^{(\ell)} \leftarrow \mathbf b^{(\ell)} - \eta\nabla_{\mathbf b^{(\ell)}}L}$$

The learning rate $\eta > 0$ controls step size.

:::add Intuition
The minus sign is there because the gradient points in the direction of steepest **increase** of the loss. Subtracting it moves the parameters toward lower loss.
:::

## 4.2.12 Mini-Batch Backpropagation

For a batch of $B$ samples, stack inputs and targets **column-wise**:

$$X = \big[\mathbf x^{(1)}\ \cdots\ \mathbf x^{(B)}\big]\in\mathbb R^{3\times B}, \qquad P\in\mathbb R^{2\times B}.$$

Then the forward pass is performed on all columns simultaneously. Let $A^{(1)}\in\mathbb R^{4\times B}$ and $O\in\mathbb R^{2\times B}$. Define

$$\Delta^{(2)} = O - P, \qquad \Delta^{(1)} = (W^{(2)})^T\Delta^{(2)} \odot f'(Z^{(1)}).$$

For mean batch loss,

$$\nabla_{W^{(2)}}L = \frac1B\Delta^{(2)}(A^{(1)})^T, \qquad \nabla_{\mathbf b^{(2)}}L = \frac1B\Delta^{(2)}\mathbf 1_B,$$

$$\nabla_{W^{(1)}}L = \frac1B\Delta^{(1)}X^T, \qquad \nabla_{\mathbf b^{(1)}}L = \frac1B\Delta^{(1)}\mathbf 1_B.$$

The all-ones vector $\mathbf 1_B$ sums the per-sample bias gradients across the batch. And $\Delta^{(2)}(A^{(1)})^T$ is $\sum_b\boldsymbol\delta^{(2)}_b(\mathbf a^{(1)}_b)^T$: the single-sample outer products, all added up in one matrix multiply. Same shapes: $(2\times B)(B\times4) = 2\times4$.

## 4.2.13 Optimization Algorithms: What Happens After Backprop?

This subsection follows the course PDF’s further-reading overview.

### Gradient descent

Uses **all** training data to compute one gradient:

$$\theta \leftarrow \theta - \eta\nabla_\theta L.$$

It is stable but expensive on large datasets.

### Stochastic / mini-batch gradient descent

Uses a random mini-batch $\mathcal B$:

$$\theta \leftarrow \theta - \eta\nabla_\theta L_{\mathcal B}.$$

The gradient is noisier but much cheaper to compute. (The mini-batch gradient is an average of samples, so its noise shrinks like $1/B$ — the $\text{Var}(\bar X) = \sigma^2/n$ fact from §1.2.2.)

### Momentum

Momentum keeps a running velocity:

$$\mathbf v_t = \mu\mathbf v_{t-1} - \eta\nabla_\theta L_t, \qquad \theta_t = \theta_{t-1} + \mathbf v_t.$$

The memory term can accelerate movement along consistent directions and reduce zig-zagging — the ball rolling downhill picks up speed (§1.1.7, §1.3.6).

### RMSProp / Adam

Adaptive methods scale updates using running statistics of gradients. In Adam,

$$\mathbf m_t = \beta_1\mathbf m_{t-1} + (1 - \beta_1)\mathbf g_t, \qquad \mathbf v_t = \beta_2\mathbf v_{t-1} + (1 - \beta_2)\mathbf g_t^2,$$

followed by bias correction and a normalized update. The key idea is that **different parameters receive different effective step sizes**: $\mathbf m$ is a running mean of the gradient (momentum), $\mathbf v$ a running mean of its square (how big it usually is), and the step is roughly $\mathbf m/\sqrt{\mathbf v}$.

## 4.2.14 Weight Initialization: Why Random Is Not Enough

The lecture did not stop at “initialize randomly.” It derived why the **scale** of the random weights matters.

### Why not initialize all weights to zero? The symmetry problem

Suppose two hidden neurons start with exactly the same incoming weights and the same bias. They receive the same input, so they produce the same pre-activation, the same activation, and therefore the same gradient. After the update, they remain identical.

Thus if all neurons start identically, they can remain **clones** of one another. Random initialization **breaks symmetry**.

:::def Important caution
Randomness solves symmetry, but the **variance** of the random weights still matters. If the weights are too small, activations and gradients shrink toward zero. If they are too large, activations and gradients can explode.
:::

### Variance propagation through one neuron

Consider

$$z = \sum_{i=1}^{n_{\text{in}}}w_ix_i + b.$$

Assume, for the variance calculation, that $w_i$ and $x_i$ are independent, approximately zero mean, and identically distributed with

$$\text{Var}(w_i) = \sigma_w^2, \qquad \text{Var}(x_i) = q.$$

Ignoring the bias variance for this argument,

$$\begin{aligned}\text{Var}(z) &= \text{Var}\Big(\sum_iw_ix_i\Big)\\ &= \sum_i\text{Var}(w_ix_i)\\ &\approx \sum_i\text{Var}(w_i)\,\text{Var}(x_i)\\ &= n_{\text{in}}\sigma_w^2q.\end{aligned}$$

(Line 2: the terms are independent, so their variances add. Line 3: for independent zero-mean $w, x$,  $\text{Var}(wx) = E[w^2x^2] - (E[wx])^2 = E[w^2]E[x^2] - 0$, using $E[XY] = E[X]E[Y]$ from §1.2.6.)

If we want the variance to stay roughly the same from one layer to the next,

$$\text{Var}(z) \approx q \qquad\Rightarrow\qquad \boxed{\sigma_w^2 \approx \frac{1}{n_{\text{in}}}}$$

for a roughly linear/symmetric activation regime. Each layer multiplies the variance by $n_{\text{in}}\sigma_w^2$; across $L$ layers that is $(n_{\text{in}}\sigma_w^2)^L$, so anything other than $\approx1$ shrinks or blows up exponentially with depth.

### He initialization for ReLU

For a symmetric zero-mean input $z$, ReLU discards the negative half. A useful approximation is

$$E[\text{ReLU}(z)^2] \approx \frac12\text{Var}(z).$$

So to keep the post-ReLU second moment from shrinking, compensate by **doubling** the incoming weight variance:

$$\text{Var}(w) \approx \frac{2}{n_{\text{in}}}.$$

Hence He initialization commonly uses

$$\boxed{W_{ij} \sim \mathcal N\Big(0,\ \frac{2}{n_{\text{in}}}\Big)}$$

This is why He initialization is naturally paired with ReLU-type activations.

### Xavier / Glorot initialization

Forward variance preservation suggests a scale related to $1/n_{\text{in}}$; backward gradient preservation suggests a scale related to $1/n_{\text{out}}$. Xavier initialization balances the two:

$$\text{Var}(w) \approx \frac{2}{n_{\text{in}} + n_{\text{out}}}.$$

A normal version is

$$\boxed{W_{ij} \sim \mathcal N\Big(0,\ \frac{2}{n_{\text{in}} + n_{\text{out}}}\Big)}$$

For a uniform distribution $U[-a, a]$,

$$\text{Var}(U[-a, a]) = \frac{a^2}{3}.$$

Set this equal to the Xavier target variance:

$$\frac{a^2}{3} = \frac{2}{n_{\text{in}} + n_{\text{out}}} \qquad\Rightarrow\qquad a = \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}.$$

Thus

$$\boxed{W_{ij} \sim U\Big[-\sqrt{\tfrac{6}{n_{\text{in}} + n_{\text{out}}}},\ \sqrt{\tfrac{6}{n_{\text{in}} + n_{\text{out}}}}\Big]}$$

Xavier is commonly paired with sigmoid/tanh-style symmetric activations.

:::ex For the running $3\to4\to2$ network
$W^{(1)}$: $n_{\text{in}} = 3$, $n_{\text{out}} = 4$.  He: $\text{Var} = 2/3 \approx 0.667$ (std $\approx0.816$).  Xavier: $\text{Var} = 2/7 \approx 0.286$, uniform bound $a = \sqrt{6/7}\approx0.926$.

$W^{(2)}$: $n_{\text{in}} = 4$, $n_{\text{out}} = 2$.  He: $\text{Var} = 2/4 = 0.5$.  Xavier: $\text{Var} = 2/6 \approx 0.333$, $a = 1$.
:::

:::def Core mathematical result
Rule of thumb from the lecture:

$$\text{ReLU / Leaky ReLU} \Rightarrow \textbf{He initialization}, \qquad \text{sigmoid / tanh} \Rightarrow \textbf{Xavier initialization}.$$

The formulas are not arbitrary constants; they are chosen to keep forward activations and backward gradients at a stable scale.
:::

:::viz init | Switch the initialization scale and the activation: each bar is the measured variance of the pre-activations at that layer.
:::

## 4.2.15 Vanishing and Exploding Gradients

Backprop multiplies derivatives repeatedly as it moves through layers. If typical factors are smaller than 1, repeated multiplication can drive gradients toward zero. If typical factors are larger than 1, gradients can grow rapidly.

- **Vanishing gradient:** early layers receive tiny updates and learn very slowly.
- **Exploding gradient:** updates become unstable and can cause numerical problems.

:::ex How fast it goes
Sigmoid’s derivative is at most $0.25$. Through 10 sigmoid layers the activation factors alone give at most $0.25^{10}\approx9.5\times10^{-7}$: the first layer hears about a millionth of the error signal. A factor of $1.5$ per layer instead gives $1.5^{10}\approx58$.
:::

Sigmoid/tanh can contribute to vanishing gradients because their derivatives become small in saturated regions. ReLU helps on its positive side because the derivative is 1, but it creates a different problem when units die on the negative side. Initialization is one of the mechanisms used to control these effects.

## 4.2.16 Depth vs. Width

**Width** is the number of neurons in a layer. **Depth** is the number of hidden/output transformations stacked sequentially.

Going **wider** increases the number of parallel features a layer can represent. Going **deeper** allows the network to **compose** features: earlier layers can learn simple patterns that later layers combine into more abstract ones.

The course notes emphasize that depth often provides more **parameter-efficient** expressivity than simply making a network very wide, although deeper networks introduce training difficulties such as vanishing/exploding gradients (§4.2.15).

## 4.2.17 Full Conceptual Example: XOR

The course PDF closes with a $2\to8\to8\to2$ network trained on XOR-like data:

$$y = \begin{cases}1, & (x_1 > 0,\ x_2 < 0) \text{ or } (x_1 < 0,\ x_2 > 0),\\ 0, & \text{otherwise}.\end{cases}$$

This pattern is **not linearly separable** in the original $(x_1, x_2)$ plane — the same XOR that defeated greedy pre-pruning in §4.1.15.

:::fig xor-data
:::

:::cap
The two classes occupy alternating quadrants, so no single straight line can separate them.
:::

:::viz xor | Press train. Switch the view to the hidden layers to see the cuts the neurons learn.
:::

:::add Intuition
The first hidden layer can create several simple **linear cuts**. ReLU turns those cuts into piecewise-linear features. The second hidden layer **recombines** them into more localized regions. By the time the representation reaches the output layer, the transformed features can be separated by a simple final linear readout.
:::

The PDF’s activation visualizations illustrate exactly this hierarchy:

- first hidden-layer neurons form primitive partitions of the plane;
- second hidden-layer neurons combine those partitions into more selective responses aligned with the alternating XOR quadrants;
- output logits become strong in the regions corresponding to their classes;
- the final decision boundary is globally nonlinear even though each individual affine operation is simple.

Compare §3.3.1: there we lifted the circle by hand with $x_1^2 + x_2^2$. For XOR the handy hand-made feature would be $x_1x_2$ (negative exactly on the $y = 1$ quadrants). The network finds an equivalent feature on its own.

## 4.2.18 A Complete Training Pass: the Whole Story in Order

For one mini-batch, neural-network training follows this cycle:

1. **Initialize** weights with an appropriate random scale (He/Xavier) and initialize biases.
2. **Forward pass:** compute each $\mathbf z^{(\ell)}$ and $\mathbf a^{(\ell)}$ until the network produces $\mathbf o$.
3. **Compute loss:** compare $\mathbf o$ with the target $\mathbf p$ (cross-entropy for classification, MSE for regression).
4. **Backpropagate:** use the chain rule from the output backward to compute every parameter gradient.
5. **Update:** apply SGD/Adam/etc. to change the weights and biases in the direction that reduces loss.
6. **Repeat** for many batches/epochs.

:::fig train-loop
:::

## 4.2.19 Exam-Style Derivation Checklist

If you are asked to derive or explain the $3\to4\to2$ network, the safest order is:

1. Write the shapes of $\mathbf x, W^{(1)}, \mathbf b^{(1)}, W^{(2)}, \mathbf b^{(2)}$.
2. Write the forward equations $\mathbf z^{(1)}, \mathbf a^{(1)}, \mathbf z^{(2)}, \mathbf o$.
3. State the loss.
4. Derive / state the softmax Jacobian:  $\dfrac{\partial o_k}{\partial z_t} = o_k(\delta_{kt} - o_t)$.
5. Use cross-entropy to obtain $\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p$.
6. Compute output-layer gradients:  $\nabla_{W^{(2)}} = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T$,  $\nabla_{\mathbf b^{(2)}} = \boldsymbol\delta^{(2)}$.
7. Backpropagate to hidden layer:  $\boldsymbol\delta^{(1)} = (W^{(2)})^T\boldsymbol\delta^{(2)} \odot f'(\mathbf z^{(1)})$.
8. Compute first-layer gradients:  $\nabla_{W^{(1)}} = \boldsymbol\delta^{(1)}\mathbf x^T$,  $\nabla_{\mathbf b^{(1)}} = \boldsymbol\delta^{(1)}$.
9. Finish with the gradient-descent update.

At every step, check that each gradient has the same shape as its parameter.

## 4.2.20 Quick Reference

:::model One-page conceptual map
**Representation:**

$$\mathbf x \xrightarrow{W^{(1)}\mathbf x + \mathbf b^{(1)}} \mathbf z^{(1)} \xrightarrow{\ f\ } \mathbf a^{(1)} \xrightarrow{W^{(2)}\mathbf a^{(1)} + \mathbf b^{(2)}} \mathbf z^{(2)} \xrightarrow{\text{softmax}} \mathbf o.$$

**Error:**  $L = -\sum_ip_i\log o_i$.    **Output delta:**  $\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p$.

**Backpropagate:**  $\boldsymbol\delta^{(1)} = (W^{(2)})^T\boldsymbol\delta^{(2)} \odot f'(\mathbf z^{(1)})$.

**Parameter gradients:**  $\nabla_{W^{(2)}} = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T$,    $\nabla_{W^{(1)}} = \boldsymbol\delta^{(1)}\mathbf x^T$.

**Update:**  $\theta \leftarrow \theta - \eta\nabla_\theta L$.

**Initialization:** random to break symmetry; variance scaled (He/Xavier) so signals do not vanish or explode.
:::

|{stack}
| Concept | Formula / rule | Meaning |
|---|---|---|
| **Layer** | $\mathbf z^{(\ell)} = W^{(\ell)}\mathbf a^{(\ell-1)} + \mathbf b^{(\ell)}$,  $\mathbf a^{(\ell)} = f(\mathbf z^{(\ell)})$ | affine map, then nonlinearity |
| **Weight index** | $w^{(\ell)}_{ij}$: to neuron $i$, from $j$ | rows = destinations |
| **No activation** | $W^{(2)}W^{(1)}\mathbf x + \mathbf c$ | collapses to one linear layer |
| **Softmax** | $o_i = e^{z_i}/\sum_je^{z_j}$ | logits $\to$ probabilities |
| **Cross-entropy** | $L = -\sum_ip_i\log o_i = -\log o_{\text{true}}$ | surprise at the true class |
| **Softmax Jacobian** | $\partial o_k/\partial z_t = o_k(\delta_{kt} - o_t)$ | $\text{diag}(\mathbf o) - \mathbf o\mathbf o^T$ |
| **Key cancellation** | $\boldsymbol\delta^{(2)} = \mathbf o - \mathbf p$ | prediction minus target |
| **Sigmoid / tanh** | $\sigma' = \sigma(1-\sigma)$;  $\tanh' = 1 - \tanh^2$ | saturate at both ends |
| **ReLU** | $\max(0,z)$,  derivative 0 or 1 | gate; can die |
| **Output gradients** | $\nabla_{W^{(2)}} = \boldsymbol\delta^{(2)}(\mathbf a^{(1)})^T$,  $\nabla_{\mathbf b^{(2)}} = \boldsymbol\delta^{(2)}$ | error $\times$ incoming activation |
| **Error to hidden** | $\boldsymbol\delta^{(1)} = (W^{(2)})^T\boldsymbol\delta^{(2)} \odot f'(\mathbf z^{(1)})$ | transpose sends error back |
| **Hidden gradients** | $\nabla_{W^{(1)}} = \boldsymbol\delta^{(1)}\mathbf x^T$,  $\nabla_{\mathbf b^{(1)}} = \boldsymbol\delta^{(1)}$ | same pattern one layer down |
| **Mini-batch** | $\frac1B\Delta^{(2)}(A^{(1)})^T$,  $\frac1B\Delta\mathbf 1_B$ | average over the batch |
| **Momentum / Adam** | $\mathbf v_t = \mu\mathbf v_{t-1} - \eta\nabla L$;  step $\approx\mathbf m/\sqrt{\mathbf v}$ | velocity; per-parameter step size |
| **Variance rule** | $\text{Var}(z) = n_{\text{in}}\sigma_w^2q$ | keep $n_{\text{in}}\sigma_w^2 \approx 1$ |
| **He** | $\mathcal N(0,\ 2/n_{\text{in}})$ | for ReLU |
| **Xavier** | $\mathcal N(0,\ \frac{2}{n_{\text{in}} + n_{\text{out}}})$;  $U[\pm\sqrt{6/(n_{\text{in}} + n_{\text{out}})}]$ | for sigmoid/tanh |
| **Vanishing / exploding** | product of many factors $<1$ or $>1$ | early layers stall or blow up |

### Notation summary

| Symbol | Meaning |
|---|---|
| $\mathbf x = \mathbf a^{(0)}$ | input feature vector |
| $W^{(\ell)}$ | weight matrix mapping layer $\ell - 1$ to layer $\ell$ |
| $\mathbf b^{(\ell)}$ | bias vector at layer $\ell$ |
| $\mathbf z^{(\ell)}$ | pre-activation (affine output) at layer $\ell$ |
| $\mathbf a^{(\ell)}$ | post-activation at layer $\ell$ |
| $f, g$ | hidden-layer activation; output-layer activation |
| $\mathbf o$ | final model output/probability vector |
| $\mathbf p$ | target/ground-truth probability vector (usually one-hot) |
| $L$ | scalar loss |
| $\boldsymbol\delta^{(\ell)}$ | gradient of loss with respect to pre-activation: $\partial L/\partial\mathbf z^{(\ell)}$ |
| $\odot$ | element-wise (Hadamard) multiplication |
| $\eta$ | learning rate |
| $n_{\text{in}}, n_{\text{out}}$ | number of inputs/outputs of a layer, used in initialization |
