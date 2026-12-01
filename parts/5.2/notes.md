:::plain
**The flow:** why order matters $\to$ carry a hidden state through time $\to$ supervision patterns $\to$ rolled vs unrolled $\to$ notation, shapes, one cell $\to$ shared parameters and the shift matrix $\to$ worked example: H$\to$E$\to$L$\to$L$\to$O $\to$ activations $\to$ BPTT: state gradient vs preactivation gradient $\to$ vanishing/exploding gradients $\to$ LSTM $\to$ GRU $\to$ worked example: vanilla vs GRU gradient flow $\to$ GRU vs LSTM.
:::

:::add Scope
These notes cover the RNN portion of the professor’s revised Chapter 5: sequence motivation, vanilla RNNs, sequence supervision patterns, matrix notation, the character-level worked example, activation functions, Backpropagation Through Time (BPTT), vanishing/exploding gradients, LSTM, GRU, and the numerical gradient-flow comparison. **Transformers are deliberately excluded.**
:::

:::fig rnn-chain
:::

## 5.2.1 Why Recurrent Neural Networks?

### Sequence data: order is part of the information

A sequence is an ordered collection

$$\mathbf x_{1:T} = (\mathbf x_1, \mathbf x_2, \dots, \mathbf x_T),$$

where the **position** of each element matters and neighboring elements are often statistically dependent. A sequence element can be a word/token, a sensor vector, an audio frame, a pose vector, or even a high-dimensional video frame.

The important difference from ordinary i.i.d. data is that **changing the order can change the meaning**. Consider the two sentences:

*I thought the movie would be terrible, but it turned out to be amazing!*\
*I thought the movie would be amazing, but it turned out to be terrible!*

They contain many of the same words, but their final sentiment is opposite because the order and context are different. (A bag-of-words count, like the frequency features from Chapter 2, can’t tell these two apart at all.)

:::ml The core problem
A standard feedforward network naturally maps a fixed vector to another fixed vector. It has no built-in notion that “what I saw earlier” should influence how I interpret the current element.
:::

Feedforward networks therefore do not naturally:

- encode temporal order and contextual dependence;
- handle variable-length input/output sequences without custom engineering;
- reuse exactly the same computation at every time step.

### The recurrent idea: carry a state through time

An RNN introduces a **hidden state** $\mathbf s_t$ that is updated every time a new input $\mathbf x_t$ arrives. Think of $\mathbf s_t$ as a compact summary of the prefix $\mathbf x_{1:t}$.

:::fig rolled-cell
:::

This immediately gives the RNN three useful properties:

1. **Parameter sharing across time:** the same $U, W, V$ are reused at every step.
2. **Memory:** $\mathbf s_t$ can preserve information from earlier inputs.
3. **Variable length:** the same cell can simply be unrolled for as many time steps as needed.

(Property 1 is the time version of the CNN’s parameter sharing, §5.1.5: a CNN reuses one filter at every *position*, an RNN reuses one cell at every *time step*.)

### Canonical supervision patterns

The same recurrent cell can support different input/output structures.

:::fig patterns
:::

:::cap
The three supervision patterns used in the course notes.
:::

Typical examples are image captioning (one-to-many), sentiment analysis (many-to-one), and sequence-to-sequence tasks such as speech recognition or translation (many-to-many).

## 5.2.2 Vanilla RNN: Forward Computation

### Rolled versus unrolled computation

The compact RNN drawing shows a loop, but for actual computation we can **unroll** it across time.

:::fig unrolled
:::

:::cap
Unrolling exposes the temporal computational graph needed for BPTT.
:::

:::ml Do not interpret the unrolled cells as different layers with different weights
They are copies of the same recurrent cell evaluated at different times. This is why RNN parameter count does **not** grow with sequence length $T$.
:::

### Notation and shapes

We use the course notation, with $d_s$ as the hidden-state dimension throughout:

$$\mathbf x_t\in\mathbb R^{d_x}, \qquad \mathbf s_t\in\mathbb R^{d_s}, \qquad \mathbf y_t\in\mathbb R^{d_y}.$$

The vanilla recurrence is

:::def Vanilla RNN
$$\begin{aligned} \mathbf a_t &= U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s, &\quad(1)\\ \mathbf s_t &= \phi(\mathbf a_t), &(2)\\ \mathbf y_t &= V\mathbf s_t + \mathbf b_y. &(3) \end{aligned}$$
:::

Here $\mathbf a_t$ is the hidden **preactivation** (introduced explicitly because it makes the BPTT derivation much easier to follow — it plays the role of $\mathbf z^{(1)}$ in §4.2.3).

| Quantity | Shape | Meaning |
|---|---|---|
| $\mathbf x_t$ | $\mathbb R^{d_x}$ | input at time $t$ |
| $\mathbf s_t$ | $\mathbb R^{d_s}$ | hidden state / memory |
| $\mathbf y_t$ | $\mathbb R^{d_y}$ | output logits |
| $U$ | $\mathbb R^{d_s\times d_x}$ | input $\to$ hidden |
| $W$ | $\mathbb R^{d_s\times d_s}$ | previous hidden $\to$ current hidden |
| $V$ | $\mathbb R^{d_y\times d_s}$ | hidden $\to$ output |
| $\mathbf b_s, \mathbf b_y$ | $\mathbb R^{d_s}, \mathbb R^{d_y}$ | biases |

The initial state $\mathbf s_0$ may be zero, learned, or produced by an encoder. In the worked example below, $\mathbf s_0 = \mathbf 0$.

### What happens inside one RNN cell?

For a single time step, the hidden state receives two information streams:

$$\underbrace{U\mathbf x_t}_{\text{current input}} + \underbrace{W\mathbf s_{t-1}}_{\text{past context}} + \underbrace{\mathbf b_s}_{\text{bias}}.$$

Then the nonlinearity produces $\mathbf s_t$, and the readout produces $\mathbf y_t$.

:::fig one-cell
:::

:::cap
One vanilla RNN cell written as the same sequence of operations used in ordinary neural networks.
:::

### Shared parameters across time

At $t = 1, 2, \dots, T$ we keep applying

$$\mathbf s_t = \phi(U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s), \qquad \mathbf y_t = V\mathbf s_t + \mathbf b_y,$$

with the **same** $U, W, V, \mathbf b_s, \mathbf b_y$. This is the temporal analogue of weight sharing: the model learns one rule for processing a sequence rather than a separate rule for every position.

:::ex Parameter count does not depend on $T$
For the worked example below ($d_x = 4$, $d_s = 3$, $d_y = 4$): $U$ has $3\cdot4 = 12$, $W$ has $3\cdot3 = 9$, $V$ has $4\cdot3 = 12$, $\mathbf b_s$ has 3 and $\mathbf b_y$ has 4:  $\boxed{40}$ parameters, whether the sequence has 4 characters or 4000.
:::

### Compact matrix view with the shift matrix

Stack the sequence as columns:

$$X = [\mathbf x_1, \dots, \mathbf x_T]\in\mathbb R^{d_x\times T}, \quad S = [\mathbf s_1, \dots, \mathbf s_T]\in\mathbb R^{d_s\times T}, \quad Y = [\mathbf y_1, \dots, \mathbf y_T]\in\mathbb R^{d_y\times T}.$$

Define the lower-shift matrix

$$Z = \begin{bmatrix} 0 & 0 & 0 & \cdots & 0\\ 1 & 0 & 0 & \cdots & 0\\ 0 & 1 & 0 & \cdots & 0\\ \vdots & \vdots & \ddots & \ddots & \vdots\\ 0 & \cdots & 0 & 1 & 0 \end{bmatrix}\in\{0, 1\}^{T\times T}.$$

Then

$$SZ = [\mathbf 0, \mathbf s_1, \mathbf s_2, \dots, \mathbf s_{T-1}],$$

so $SZ$ is simply the state sequence delayed by one step. The entire recurrence can be written compactly as

$$\boxed{S = \phi(UX + WSZ + \mathbf b_s\mathbf 1_T^T), \qquad Y = VS + \mathbf b_y\mathbf 1_T^T.}$$

:::add Added clarification
**Which way the ones go.** Column $t$ of $SZ$ is $S$ times column $t$ of $Z$ (§1.1.1: a matrix times a column picks a combination of its columns). With the ones just below the diagonal as printed ($Z_{t+1,t} = 1$), column $t$ of $Z$ is $\mathbf e_{t+1}$, so right-multiplying gives $SZ = [\mathbf s_2, \dots, \mathbf s_T, \mathbf 0]$ — shifted the other way. For $SZ = [\mathbf 0, \mathbf s_1, \dots, \mathbf s_{T-1}]$ use $Z^T$ (ones just *above* the diagonal, $Z_{t-1,t} = 1$), i.e. $S Z^T$. The lower-shift $Z$ as printed is the right delay when it multiplies from the left on row-stacked data: $Z S^T = [\mathbf 0, \mathbf s_1, \dots, \mathbf s_{T-1}]^T$. The idea is unchanged either way.
:::

:::ml Example
The shift matrix is not a new learnable object. It is just a neat algebraic device that says: “for every column/time step, use the previous state.” It becomes useful when reasoning about gradient products across time.
:::

### Batching, padding, and complexity

For batch size $B$ and padded sequence length $T$:

$$X\in\mathbb R^{B\times T\times d_x}, \qquad S\in\mathbb R^{B\times T\times d_s}, \qquad Y\in\mathbb R^{B\times T\times d_y}.$$

A **mask** indicates which time positions are real rather than padding. Per-example time cost is approximately

$$O\big(T(d_sd_x + d_s^2 + d_yd_s)\big),$$

and storing all hidden states for training costs $O(Td_s)$. (The three terms are the three matrix–vector products $U\mathbf x_t$, $W\mathbf s_{t-1}$, $V\mathbf s_t$ at each step. The $T$ steps must run one after another — $\mathbf s_t$ needs $\mathbf s_{t-1}$ — so unlike a CNN layer they can’t be computed in parallel across time.)

## 5.2.3 Worked Example: Character-Level Prediction

### Task and one-hot inputs

The course example uses the sequence

$$\text{H}\to\text{E}\to\text{L}\to\text{L}\to\text{O}$$

and feeds H, E, L, L to predict the next character at every step (many-to-many). The vocabulary is

$$\mathcal V = \{\text{H}, \text{E}, \text{L}, \text{O}\}, \qquad |\mathcal V| = 4,$$

with one-hot vectors (§2.1.5)

$$\mathbf x_{\text H} = \begin{bmatrix}1\\0\\0\\0\end{bmatrix}, \quad \mathbf x_{\text E} = \begin{bmatrix}0\\1\\0\\0\end{bmatrix}, \quad \mathbf x_{\text L} = \begin{bmatrix}0\\0\\1\\0\end{bmatrix}, \quad \mathbf x_{\text O} = \begin{bmatrix}0\\0\\0\\1\end{bmatrix}.$$

We use $d_s = 3$, $\mathbf s_0 = \mathbf 0$, and

$$\begin{aligned} \mathbf s_t &= \tanh(U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s),\\ \mathbf y_t &= V\mathbf s_t + \mathbf b_y,\\ \hat{\mathbf p}_t &= \text{softmax}(\mathbf y_t). \end{aligned}$$

### Given pretrained parameters

$$U = \begin{bmatrix}0.2870 & 0.8461 & 0.5724 & 0.4868\\ 0.9029 & 0.8715 & 0.6911 & 0.1899\\ 0.5375 & 0.0922 & 0.5582 & 0.4915\end{bmatrix},$$

$$W = \begin{bmatrix}0.4270 & 0 & 0\\ 0 & 0.4270 & 0\\ 0 & 0 & 0.4270\end{bmatrix}, \qquad \mathbf b_s = \begin{bmatrix}0.567001\\0.567001\\0.567001\end{bmatrix}, \qquad \mathbf b_y = \mathbf 0,$$

$$V = \begin{bmatrix}0.3717 & 0.9748 & 0.8300\\ 0.3914 & 0.2826 & 0.6598\\ 0.6499 & 0.0982 & 0.3343\\ 0.9127 & 0.3258 & 0.9531\end{bmatrix}.$$

### Step 1: input H

Because $\mathbf x_1 = \mathbf x_{\text H}$ is one-hot, $U\mathbf x_1$ simply selects the first column of $U$:

$$U\mathbf x_1 = \begin{bmatrix}0.2870\\0.9029\\0.5375\end{bmatrix}.$$

Since $\mathbf s_0 = \mathbf 0$,

$$W\mathbf s_0 = \mathbf 0.$$

Therefore

$$\mathbf a_1 = U\mathbf x_1 + \mathbf b_s = \begin{bmatrix}0.8540\\1.4699\\1.1045\end{bmatrix}, \qquad \mathbf s_1 = \tanh(\mathbf a_1) = \boxed{\begin{bmatrix}0.6932\\0.8996\\0.8021\end{bmatrix}}.$$

Read out the logits:

$$\mathbf y_1 = V\mathbf s_1 = \begin{bmatrix}1.8003\\1.0547\\0.8070\\1.6902\end{bmatrix}.$$

After softmax,

$$\hat{\mathbf p}_1\approx\boxed{\begin{bmatrix}0.3649\\0.1731\\0.1351\\0.3269\end{bmatrix}}.$$

The largest probability is H, although the target at this step is E. The cross-entropy loss is

$$\boxed{\ell_1 = -\log\hat{\mathbf p}_1[\text E] = 1.753711.}$$

(That’s §4.2.6: with a one-hot target only the true class’s probability matters, $-\ln0.17313 = 1.7537$.)

:::ml Why one-hot inputs make this easy
Multiplying $U$ by a one-hot vector selects one column of $U$. So each character initially chooses its learned input embedding/column before recurrence adds historical context through $W\mathbf s_{t-1}$.
:::

### Steps 2–4

At later steps, the recurrence term $W\mathbf s_{t-1}$ is no longer zero. The calculation is the same each time:

$$\mathbf a_t = U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s \to \mathbf s_t = \tanh(\mathbf a_t) \to \mathbf y_t = V\mathbf s_t \to \hat{\mathbf p}_t = \text{softmax}(\mathbf y_t).$$

:::ex Step 2 written out (input E)
$U\mathbf x_{\text E}$ is the second column of $U$, and $W = 0.427I$ just scales $\mathbf s_1$:

$$\mathbf a_2 = \begin{bmatrix}0.8461\\0.8715\\0.0922\end{bmatrix} + \begin{bmatrix}0.2960\\0.3841\\0.3425\end{bmatrix} + \begin{bmatrix}0.5670\\0.5670\\0.5670\end{bmatrix} = \begin{bmatrix}1.7091\\1.8226\\1.0017\end{bmatrix} \ \Rightarrow\ \mathbf s_2 = \tanh(\mathbf a_2) = \begin{bmatrix}0.9365\\0.9491\\0.7623\end{bmatrix}.$$

That middle vector $W\mathbf s_1 = 0.427\,\mathbf s_1$ is the “memory of H” being added in.
:::

The course values are summarized below.

| $t$ | input | $\mathbf s_t^T$ | $\hat{\mathbf p}_t^T = [\text H, \text E, \text L, \text O]$ | prediction | target |
|---|---|---|---|---|---|
| 1 | H | $[0.6932, 0.8996, 0.8021]$ | $[0.3649, 0.1731, 0.1351, 0.3269]$ | H | E |
| 2 | E | $[0.9365, 0.9491, 0.7623]$ | $[0.3527, 0.1636, 0.1365, 0.3473]$ | H | L |
| 3 | L | $[0.9120, 0.9307, 0.8958]$ | $[0.3541, 0.1625, 0.1295, 0.3540]$ | H | L |
| 4 | L | $[0.9102, 0.9296, 0.9065]$ | $[0.3542, 0.1624, 0.1289, 0.3545]$ | O | O |

The corresponding losses in the notes are

$$\ell_1 = 1.753711, \qquad \ell_2 = 1.991525, \qquad \ell_3 = 2.044423, \qquad \ell_4 = 1.037102.$$

The final prediction is O. Importantly, the margin is extremely small: $\hat{\mathbf p}_4[\text O]\approx0.35448$ versus $\hat{\mathbf p}_4[\text H]\approx0.35423$. This example is therefore meant to teach the mechanics of the forward pass, not to demonstrate a confident language model. (Same at $t = 3$: H wins with 0.3541 against O’s 0.3540.)

:::add Exam pattern
If a question gives you $U, W, V, \mathbf s_0$, biases, and a short input sequence, do not jump ahead. At every time step compute in this order: $U\mathbf x_t$, $W\mathbf s_{t-1}$, hidden preactivation, nonlinearity, logits, then softmax/loss if requested.
:::

:::viz hello-rnn | Press next step to run the forward pass one character at a time. Drag $w$ to change how much of $\mathbf s_{t-1}$ comes back in.
:::

## 5.2.4 Activation Functions in RNNs

The activation controls both the state dynamics and how gradients survive repeated multiplication during BPTT. (Same three functions as §4.2.9; what’s new is that in an RNN the *same* activation is applied again at every time step.)

### tanh

$$\phi(z) = \tanh z = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \qquad \phi'(z) = 1 - \tanh^2z.$$

It is bounded in $[-1, 1]$, which stabilizes activations, but when $|z|$ is large it saturates and $\phi'(z)\approx0$. That is the source of vanishing-gradient pressure. (In the worked example the states sit around 0.9, where $1 - 0.9^2 = 0.19$: already well into saturation.)

### Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)(1 - \sigma(z))\le0.25.$$

The derivative is never larger than 0.25, so sigmoid is particularly vulnerable to vanishing gradients when used as the main recurrent nonlinearity. It remains useful inside LSTM/GRU **gates** because gates need outputs in $(0, 1)$.

### ReLU and the IRNN idea

$$\phi(z) = \max(0, z), \qquad \phi'(z) = \begin{cases}1, & z > 0,\\ 0, & z < 0.\end{cases}$$

In the positive regime, ReLU avoids saturation. But negative units have zero gradient. The notes mention the **IRNN** idea, where $W = I$ initially so that

$$\mathbf s_t = \max(\mathbf 0, \mathbf s_{t-1} + U\mathbf x_t + \mathbf b_s),$$

which creates an identity-like route for gradients while units stay active.

| Activation | Range | Derivative scale | RNN behavior |
|---|---|---|---|
| **tanh** | $[-1, 1]$ | $[0, 1]$ | stable states, can saturate |
| **Sigmoid** | $(0, 1)$ | $\le0.25$ | strong vanishing; useful for gates |
| **ReLU** | $[0, \infty)$ | 0 or 1 | cleaner gradients when active, dead-unit risk |

## 5.2.5 Backpropagation Through Time (BPTT)

### Why ordinary backprop becomes “through time”

Suppose the total sequence loss is

$$L = \sum_{t=1}^T\ell_t.$$

The parameters are shared:

$$\theta = \{U, W, V, \mathbf b_s, \mathbf b_y\}.$$

The key complication is that $\mathbf s_t$ affects not only the current output $\mathbf y_t$, but also $\mathbf s_{t+1}, \mathbf s_{t+2}, \dots$, and therefore every later loss.

:::fig bptt-chain
:::

:::cap
The forward recurrence runs left-to-right; BPTT traverses the unrolled graph right-to-left.
:::

### Separate state gradient from preactivation gradient

To mirror the ANN derivation (§4.2.10), define

$$\mathbf a_t = U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s, \qquad \mathbf s_t = \phi(\mathbf a_t).$$

We will use

$$\boxed{\mathbf g_t := \frac{\partial L}{\partial\mathbf s_t}}$$

for the gradient arriving at the state, and

$$\boxed{\boldsymbol\delta_t := \frac{\partial L}{\partial\mathbf a_t} = \mathbf g_t\odot\phi'(\mathbf a_t)}$$

for the gradient after passing through the hidden activation.

This distinction prevents a common source of confusion: the gradient with respect to $\mathbf s_t$ is not yet the gradient used directly for $U, W, \mathbf b_s$; we must still multiply elementwise by $\phi'(\mathbf a_t)$. (Exactly Stage D $\to$ Stage E in §4.2.10: $\partial L/\partial\mathbf a^{(1)}$ first, then $\odot f'(\mathbf z^{(1)})$.)

### Where does $\mathbf g_t$ come from?

State $\mathbf s_t$ has two outgoing routes:

1. the local output $\mathbf y_t = V\mathbf s_t + \mathbf b_y$, which contributes the local loss $\ell_t$;
2. the future state $\mathbf s_{t+1} = \phi(U\mathbf x_{t+1} + W\mathbf s_t + \mathbf b_s)$, which carries all later losses.

Therefore, by the multivariable chain rule (two paths, so add them, §1.3.4),

$$\mathbf g_t = \frac{\partial\ell_t}{\partial\mathbf s_t} + \left(\frac{\partial\mathbf s_{t+1}}{\partial\mathbf s_t}\right)^T\mathbf g_{t+1}.$$

Since

$$\frac{\partial\mathbf s_{t+1}}{\partial\mathbf s_t} = \text{diag}(\phi'(\mathbf a_{t+1}))W,$$

(the Jacobian of $\mathbf a_{t+1}$ w.r.t. $\mathbf s_t$ is $W$; the elementwise $\phi$ has a diagonal Jacobian, §1.3.3) we obtain

$$\mathbf g_t = \frac{\partial\ell_t}{\partial\mathbf s_t} + W^T\text{diag}(\phi'(\mathbf a_{t+1}))\mathbf g_{t+1}.$$

Equivalently, using the preactivation gradient $\boldsymbol\delta_{t+1}$,

$$\mathbf g_t = \frac{\partial\ell_t}{\partial\mathbf s_t} + W^T\boldsymbol\delta_{t+1}.$$

If the local loss depends on $\mathbf y_t$ and $\mathbf y_t = V\mathbf s_t + \mathbf b_y$, then

$$\frac{\partial\ell_t}{\partial\mathbf s_t} = V^T\frac{\partial\ell_t}{\partial\mathbf y_t}.$$

So the practical recurrence becomes

:::def BPTT state recurrence
$$\mathbf g_t = V^T\frac{\partial\ell_t}{\partial\mathbf y_t} + W^T\boldsymbol\delta_{t+1}, \qquad \boldsymbol\delta_t = \mathbf g_t\odot\phi'(\mathbf a_t).$$
:::

:::ml Example
This is exactly the same idea as ordinary backprop through a hidden layer, except the same hidden block appears repeatedly in time. The future term $W^T\boldsymbol\delta_{t+1}$ is what makes it **Backpropagation Through Time**.
:::

:::ex $\partial\ell_t/\partial\mathbf y_t$ in the worked example
With softmax + cross-entropy, §4.2.8 gives $\mathbf r_t = \partial\ell_t/\partial\mathbf y_t = \hat{\mathbf p}_t - \mathbf p_t$. At $t = 1$ (target E):

$$\mathbf r_1 = \begin{bmatrix}0.3649\\0.1731\\0.1351\\0.3269\end{bmatrix} - \begin{bmatrix}0\\1\\0\\0\end{bmatrix} = \begin{bmatrix}0.3649\\-0.8269\\0.1351\\0.3269\end{bmatrix}.$$

Pushing the E logit up and the others down; $V^T\mathbf r_1$ then sends that back to $\mathbf s_1$.
:::

### Unrolling the chain rule

Repeated substitution shows that a future loss at time $k$ influences $\mathbf s_t$ through products of Jacobians:

$$\frac{\partial\mathbf s_k}{\partial\mathbf s_t} = \prod_{i=t+1}^k\text{diag}(\phi'(\mathbf a_i))W.$$

Hence the gradient at an early time contains contributions of the form

$$\left(\prod_{i=t+1}^kW^T\text{diag}(\phi'(\mathbf a_i))\right)\frac{\partial\ell_k}{\partial\mathbf s_k}.$$

These repeated products are the mathematical origin of vanishing and exploding gradients. (The product is written with the latest factor on the left: $\frac{\partial\mathbf s_k}{\partial\mathbf s_t} = J_k J_{k-1}\cdots J_{t+1}$.)

### Gradients with respect to shared parameters

Once the local preactivation gradients $\boldsymbol\delta_t = \partial L/\partial\mathbf a_t$ are known, parameter gradients look just like an ordinary affine layer, but contributions are **summed over all time steps** because the parameters are shared.

**Hidden-to-hidden matrix $W$.** At time $t$,

$$\mathbf a_t = U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s$$

contains the term $W\mathbf s_{t-1}$, so

$$\boxed{\frac{\partial L}{\partial W} = \sum_{t=1}^T\boldsymbol\delta_t\mathbf s_{t-1}^T.}$$

**Input-to-hidden matrix $U$.**

$$\boxed{\frac{\partial L}{\partial U} = \sum_{t=1}^T\boldsymbol\delta_t\mathbf x_t^T.}$$

**Hidden bias.**

$$\boxed{\frac{\partial L}{\partial\mathbf b_s} = \sum_{t=1}^T\boldsymbol\delta_t.}$$

**Readout $V, \mathbf b_y$.** Let $\mathbf r_t := \partial\ell_t/\partial\mathbf y_t$. Then

$$\boxed{\frac{\partial L}{\partial V} = \sum_{t=1}^T\mathbf r_t\mathbf s_t^T, \qquad \frac{\partial L}{\partial\mathbf b_y} = \sum_{t=1}^T\mathbf r_t.}$$

(Each term is §4.2.10’s “error at the destination $\times$ input from the source”, and the sum over $t$ is the same summing as the shared CNN filter in §5.1.5, just over time instead of space.)

:::add Shape check
$\boldsymbol\delta_t\mathbf s_{t-1}^T$ has shape $(d_s\times1)(1\times d_s) = d_s\times d_s$, exactly the shape of $W$. Similarly, $\boldsymbol\delta_t\mathbf x_t^T$ has shape $d_s\times d_x$, exactly the shape of $U$.
:::

### Algorithmic view

**Forward:** store $\mathbf a_t, \mathbf s_t, \mathbf y_t$ for $t = 1, \dots, T$.

**Backward:** start from the last time step and iterate $t = T, T-1, \dots, 1$:

$$\begin{aligned} \mathbf r_t &= \frac{\partial\ell_t}{\partial\mathbf y_t},\\ \mathbf g_t &= V^T\mathbf r_t + W^T\boldsymbol\delta_{t+1},\\ \boldsymbol\delta_t &= \mathbf g_t\odot\phi'(\mathbf a_t), \end{aligned}$$

with $\boldsymbol\delta_{T+1} = \mathbf 0$, then accumulate the parameter-gradient sums above.

:::viz bptt-hello | Press one step back to run BPTT from $t=4$ to $t=1$; at $t=1$ the shared-parameter sums appear. Drag $w$ and watch the future part grow or shrink.
:::

### Truncated BPTT

For long sequences, storing and backpropagating through the entire unrolled graph can be expensive and numerically unstable. **Truncated BPTT** backpropagates only through a window of $k$ time steps (for example, $k = 20$), then detaches the older history.

:::ml Example
Truncation is a computational compromise: the forward state may continue for a long sequence, but the gradient is prevented from tracing arbitrarily far into the past.
:::

## 5.2.6 Vanishing and Exploding Gradients

### Why repeated Jacobians are dangerous

The sensitivity of a late state to an early one is

$$\boxed{\frac{\partial\mathbf s_T}{\partial\mathbf s_t} = \prod_{k=t+1}^T\text{diag}(\phi'(\mathbf a_k))W.}$$

Every additional time step introduces another matrix factor. If each factor tends to contract vectors, the product shrinks exponentially; if each tends to amplify them, it grows exponentially. (Same story as depth in §4.2.15, except here the “depth” is the sequence length, and the *same* $W$ appears in every factor.)

### Simplified scalar intuition

Suppose $\phi'(z)\approx\alpha$ and let $\rho(W)$ denote the largest absolute eigenvalue of $W$. Then approximately

$$\boxed{\|\mathbf g_t\|\approx(\alpha\rho(W))^{T-t}\|\mathbf g_T\|.}$$

Therefore:

$$\alpha\rho(W) < 1 \Rightarrow \text{vanishing}, \qquad \alpha\rho(W) > 1 \Rightarrow \text{exploding}.$$

For $W = P\Lambda P^{-1}$, powers of $W$ contain $\Lambda^{T-t}$, so each eigenmode is scaled by $\lambda_i^{T-t}$. This makes the exponential behavior explicit. (Diagonalization, §1.1.6: $W^n = P\Lambda^nP^{-1}$, and $\lambda^n$ for $|\lambda| < 1$ dies, for $|\lambda| > 1$ blows up.)

:::fig growth-decay
:::

:::cap
Repeated factors smaller or larger than one create exponential decay or growth ($0.75^{10}\approx0.056$, $1.12^{10}\approx3.11$).
:::

### Role of activation saturation

For tanh,

$$\phi'(z) = 1 - \tanh^2z\le1.$$

When $|z|$ is large, $\phi'(z)\approx0$, so even a reasonable recurrent matrix can be overwhelmed by repeated near-zero derivatives. For sigmoid the maximum derivative is only 0.25, making the problem stronger.

:::def What vanishing gradients mean practically
The model cannot assign credit to very early inputs. A late loss produces almost no learning signal for events many time steps in the past. Exploding gradients are the opposite: updates become numerically huge and unstable.
:::

:::add Added note
**The usual fix for exploding gradients** is **gradient clipping**: if $\|\mathbf g\| > \tau$, rescale $\mathbf g\leftarrow\tau\,\mathbf g/\|\mathbf g\|$ before the update. It keeps the direction and caps the step size. Vanishing gradients can’t be fixed by rescaling (the direction information is already lost in the noise), which is why the real fix is architectural: gates.
:::

This motivates **gated RNNs**, whose goal is to create controlled paths where information and gradients can pass with much less distortion.

## 5.2.7 Long Short-Term Memory (LSTM)

### The central design change

A vanilla RNN overwrites the whole state through

$$\mathbf s_t = \phi(U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s).$$

An LSTM introduces a separate **cell state** $\mathbf c_t$ designed to carry memory through time with **additive** updates. Three sigmoid gates decide what to forget, what to write, and what to reveal.

For $\star\in\{I, F, O, c\}$,

$$U_\star\in\mathbb R^{d_s\times d_x}, \qquad W_\star\in\mathbb R^{d_s\times d_s}, \qquad \mathbf b_\star\in\mathbb R^{d_s}.$$

### Equations and interpretation

:::def LSTM
$$\begin{aligned} I_t &= \sigma(U_I\mathbf x_t + W_I\mathbf s_{t-1} + \mathbf b_I) && \text{input gate},\\ F_t &= \sigma(U_F\mathbf x_t + W_F\mathbf s_{t-1} + \mathbf b_F) && \text{forget gate},\\ O_t &= \sigma(U_O\mathbf x_t + W_O\mathbf s_{t-1} + \mathbf b_O) && \text{output gate},\\ \tilde{\mathbf c}_t &= \tanh(U_c\mathbf x_t + W_c\mathbf s_{t-1} + \mathbf b_c) && \text{candidate content},\\ \mathbf c_t &= F_t\odot\mathbf c_{t-1} + I_t\odot\tilde{\mathbf c}_t,\\ \mathbf s_t &= O_t\odot\tanh(\mathbf c_t). \end{aligned}$$
:::

The optional readout remains

$$\mathbf y_t = V\mathbf s_t + \mathbf b_y, \qquad \hat{\mathbf p}_t = \text{softmax}(\mathbf y_t).$$

:::fig lstm-flow
:::

:::cap
Conceptual LSTM information flow: forget old memory, write selected new content, then expose part of the cell state as $\mathbf s_t$.
:::

:::ml Gate intuition
Sigmoid outputs lie in $(0, 1)$, so each dimension behaves like a learnable valve. $F_t\approx1$ keeps old memory; $F_t\approx0$ forgets it. $I_t$ controls writing; $O_t$ controls exposure of the memory as the hidden state.
:::

:::add Added note
**Why the cell state is a highway.** Along the top path, ignoring the small terms from the gates’ own dependence on $\mathbf s_{t-1}$,

$$\frac{\partial\mathbf c_t}{\partial\mathbf c_{t-1}}\approx\text{diag}(F_t).$$

No $W$ and no $\tanh'$ in that factor: if the network learns $F_t\approx1$, the gradient passes back through many steps almost unchanged. That’s the same trick as ResNet’s skip connection, §5.1.13 (a $+I$ path), and the same idea as the GRU’s $(1 - Z_t)$ path below.
:::

## 5.2.8 Gated Recurrent Unit (GRU)

### Simpler gating with one state

The GRU merges the LSTM’s cell and hidden state into a single state $\mathbf s_t$ and uses only two gates:

- **reset gate** $R_t$;
- **update gate** $Z_t$.

For $\star\in\{Z, R, h\}$,

$$U_\star\in\mathbb R^{d_s\times d_x}, \qquad W_\star\in\mathbb R^{d_s\times d_s}, \qquad \mathbf b_\star\in\mathbb R^{d_s}.$$

(Not the shift matrix $Z$ from §5.2.2: here $Z_t$ is the update gate.)

### GRU equations

:::def GRU
$$\begin{aligned} Z_t &= \sigma(U_Z\mathbf x_t + W_Z\mathbf s_{t-1} + \mathbf b_Z),\\ R_t &= \sigma(U_R\mathbf x_t + W_R\mathbf s_{t-1} + \mathbf b_R),\\ \tilde{\mathbf s}_t &= \tanh\big(U_h\mathbf x_t + W_h(R_t\odot\mathbf s_{t-1}) + \mathbf b_h\big),\\ \mathbf s_t &= (1 - Z_t)\odot\mathbf s_{t-1} + Z_t\odot\tilde{\mathbf s}_t. \end{aligned}$$
:::

The readout is again

$$\mathbf y_t = V\mathbf s_t + \mathbf b_y, \qquad \hat{\mathbf p}_t = \text{softmax}(\mathbf y_t).$$

### What the two gates actually do

**Reset gate $R_t$.** It decides how much of $\mathbf s_{t-1}$ is allowed into the candidate $\tilde{\mathbf s}_t$. If $R_t\approx0$, the candidate is generated mostly from the current input and effectively ignores old context.

**Update gate $Z_t$.** It mixes old memory with the candidate:

$$\mathbf s_t = (1 - Z_t)\odot\mathbf s_{t-1} + Z_t\odot\tilde{\mathbf s}_t.$$

Thus:

$$Z_t\approx0 \Rightarrow \mathbf s_t\approx\mathbf s_{t-1} \ \text{(remember)}, \qquad Z_t\approx1 \Rightarrow \mathbf s_t\approx\tilde{\mathbf s}_t \ \text{(refresh)}.$$

(Each coordinate of $\mathbf s_t$ is a convex combination of old and new, §1.3.6: weights $1 - Z_t$ and $Z_t$ add to 1.)

:::fig gru-flow
:::

:::cap
GRU information flow: a memory-copy branch and a candidate-update branch are mixed by the update gate.
:::

### Why this helps gradients

Ignoring the small derivative terms caused by the gates themselves, the step-to-step Jacobian is approximately

$$\frac{\partial\mathbf s_t}{\partial\mathbf s_{t-1}}\approx(1 - Z_t) + Z_t\tanh'(\cdot)W_hR_t.$$

When the model wants to remember, it can learn $Z_t$ small, giving

$$\boxed{\frac{\partial\mathbf s_t}{\partial\mathbf s_{t-1}}\approx1 - Z_t\approx1.}$$

This creates a near-identity “highway” for both information and gradients, something the vanilla RNN does not have.

### GRU edge cases

| Gate regime | Approximate update | Meaning |
|---|---|---|
| **$Z_t\approx0$** | $\mathbf s_t\approx\mathbf s_{t-1}$ | Preserve memory; strong identity gradient path. |
| **$Z_t\approx1$** | $\mathbf s_t\approx\tilde{\mathbf s}_t$ | Overwrite state with candidate; gradient depends more on candidate nonlinearity. |
| **$R_t\approx0$** | $\tilde{\mathbf s}_t\approx\tanh(U_h\mathbf x_t + \mathbf b_h)$ | Candidate ignores history; useful for resets/new segments. |
| **$R_t\approx1$** | $\tilde{\mathbf s}_t\approx\tanh(U_h\mathbf x_t + W_h\mathbf s_{t-1} + \mathbf b_h)$ | Candidate fully uses past context. |
| **$Z\approx0$, $R\approx0$** | $\mathbf s_t\approx\mathbf s_{t-1}$ | Memory copy; candidate irrelevant. |
| **$Z\approx1$, $R\approx0$** | $\mathbf s_t\approx\tanh(U_h\mathbf x_t + \mathbf b_h)$ | Hard reset / input-driven transformation. |
| **$Z\approx1$, $R\approx1$** | $\mathbf s_t\approx\tanh(U_h\mathbf x_t + W_h\mathbf s_{t-1} + \mathbf b_h)$ | Vanilla-like candidate fully overwrites old state. |
| **Intermediate** | convex mixture | Typical learned regime: adaptive balance between old and new information. |

(The $Z\approx1$, $R\approx1$ row *is* the vanilla RNN of §5.2.2 with $\phi = \tanh$: so the GRU contains the vanilla RNN as a special case.)

## 5.2.9 Worked Example: Vanilla RNN vs GRU Gradient Flow

The professor’s numerical example isolates exactly why gating helps. Consider a scalar sequence of length $T = 10$ with final-time squared error

$$L = \frac12(s_T - y^*)^2, \qquad \frac{\partial L}{\partial s_T} = s_T - y^*.$$

Assume the tanh derivative is approximately

$$\tanh'(z)\approx\alpha = 0.25.$$

### Vanilla RNN: rapid vanishing

For

$$s_t = \tanh(ux_t + ws_{t-1} + b),$$

the distant gradient is approximately

$$\frac{\partial L}{\partial s_t}\approx\frac{\partial L}{\partial s_T}(w\alpha)^{T-t}.$$

Choose

$$w = 0.8, \quad \alpha = 0.25 \quad\Rightarrow\quad w\alpha = 0.20.$$

So each step backward multiplies the gradient by 0.20.

| | | | | | | | | | | |
|---|---|---|---|---|---|---|---|---|---|---|
| $t$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| $T - t$ | 9 | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |
| $(0.2)^{T-t}$ | $5.12{\times}10^{-7}$ | $2.56{\times}10^{-6}$ | $1.28{\times}10^{-5}$ | $6.4{\times}10^{-5}$ | $3.2{\times}10^{-4}$ | $1.6{\times}10^{-3}$ | $8{\times}10^{-3}$ | .04 | .2 | 1 |

At $t = 1$, the gradient is only about $5\times10^{-7}$ of the terminal gradient. The early input receives essentially no learning signal.

### GRU Case 1: preserve memory

For a simplified scalar GRU, let the gates stabilize at constants $Z_t = z$ and $R_t = r$. Ignoring the smaller gate-derivative terms,

$$g := \frac{\partial s_t}{\partial s_{t-1}}\approx(1 - z) + z\alpha w_hr.$$

Choose

$$z = 0.10, \qquad r = 0.$$

Then

$$g = 1 - z = 0.90,$$

so

$$\frac{\partial L}{\partial s_t}\approx\frac{\partial L}{\partial s_T}(0.90)^{T-t}.$$

| | | | | | | | | | | |
|---|---|---|---|---|---|---|---|---|---|---|
| $t$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| $(0.9)^{T-t}$ | .387 | .430 | .478 | .531 | .590 | .656 | .729 | .810 | .900 | 1.000 |

Compare the earliest gradient:

$$\boxed{0.387\ \text{(GRU)} \quad\text{vs}\quad 5.12\times10^{-7}\ \text{(vanilla)}.}$$

That is the “gradient highway” effect. (A ratio of about $7.6\times10^5$.)

### GRU Case 2: moderate updating

Let

$$z = 0.3, \qquad r = 1, \qquad w_h = 1, \qquad \alpha = 0.25.$$

Then

$$g\approx(1 - 0.3) + 0.3(0.25)(1)(1) = \boxed{0.775}.$$

The gradient decays as

$$(0.775)^{T-t},$$

which is still far healthier than the vanilla factor $(0.20)^{T-t}$. (At $t = 1$: $0.775^9\approx0.101$.)

:::fig gru-multiplier
:::

:::cap
The numerical example makes the difference in long-range gradient survival explicit.
:::

:::viz gru-vs-vanilla | Switch between Case 1 and Case 2, or drag $w$, $\alpha$, $z$, $r$, $w_h$; the dots at $t=1$ are the earliest gradient.
:::

:::def What changed?
The vanilla RNN is forced through $w\tanh'(\cdot)$ at every step. The GRU can instead choose a largely **linear copy path** $(1 - Z_t)\mathbf s_{t-1}$. When $Z_t$ is small, the model deliberately avoids repeatedly squeezing old information through tanh.
:::

## 5.2.10 GRU versus LSTM

|  | GRU | LSTM |
|---|---|---|
| **Gates** | 2: update $Z_t$, reset $R_t$ | 3: input $I_t$, forget $F_t$, output $O_t$ |
| **Separate cell state** | No; uses $\mathbf s_t$ only | Yes; $\mathbf c_t$ is distinct from $\mathbf s_t$ |
| **Parameters** | Fewer | More |
| **Throughput / memory** | Generally higher / lower | Generally lower / higher |
| **Course framing** | strong simpler baseline | more expressive explicit memory; often useful for long dependencies |
| **Readout** | $\mathbf y_t = V\mathbf s_t + \mathbf b_y$ | $\mathbf y_t = V\mathbf s_t + \mathbf b_y$ |

:::ex “Fewer” vs “more”, counted
Each gate or candidate is one $(U_\star, W_\star, \mathbf b_\star)$ block with $d_sd_x + d_s^2 + d_s$ parameters. Vanilla RNN: 1 block; GRU: 3 ($Z$, $R$, $h$); LSTM: 4 ($I$, $F$, $O$, $c$). With the worked example’s $d_x = 4$, $d_s = 3$: one block is $12 + 9 + 3 = 24$, so vanilla 24, GRU 72, LSTM 96 (plus the same readout $V, \mathbf b_y$ for all three).
:::

Both architectures solve the same basic problem: give the recurrent model a learnable way to **preserve information** instead of forcing every step to completely overwrite the hidden state.

## 5.2.11 Final Exam-Focused Summary

:::def The RNN story in one chain
$$\begin{gathered} \text{sequence order matters} \Rightarrow \text{carry hidden state } \mathbf s_t \Rightarrow \text{share } U, W, V \text{ across time}\\ \Rightarrow \text{train by BPTT} \Rightarrow \text{repeated Jacobians can vanish/explode}\\ \Rightarrow \text{LSTM/GRU add gated memory paths}. \end{gathered}$$
:::

### Equations worth knowing

$$\begin{aligned} \text{Vanilla RNN:}\quad & \mathbf s_t = \phi(U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s), \qquad \mathbf y_t = V\mathbf s_t + \mathbf b_y.\\ \text{BPTT state recurrence:}\quad & \mathbf g_t = V^T\mathbf r_t + W^T\boldsymbol\delta_{t+1}, \qquad \boldsymbol\delta_t = \mathbf g_t\odot\phi'(\mathbf a_t).\\ \text{Parameter gradients:}\quad & \frac{\partial L}{\partial W} = \sum_t\boldsymbol\delta_t\mathbf s_{t-1}^T, \qquad \frac{\partial L}{\partial U} = \sum_t\boldsymbol\delta_t\mathbf x_t^T.\\ \text{Gradient product:}\quad & \frac{\partial\mathbf s_T}{\partial\mathbf s_t} = \prod_{k=t+1}^T\text{diag}(\phi'(\mathbf a_k))W.\\ \text{LSTM memory:}\quad & \mathbf c_t = F_t\odot\mathbf c_{t-1} + I_t\odot\tilde{\mathbf c}_t, \qquad \mathbf s_t = O_t\odot\tanh(\mathbf c_t).\\ \text{GRU memory:}\quad & \mathbf s_t = (1 - Z_t)\odot\mathbf s_{t-1} + Z_t\odot\tilde{\mathbf s}_t. \end{aligned}$$

### What you should be able to do on an exam

- Explain why a feedforward network is awkward for variable-length, order-dependent data.
- Draw/interpret a rolled and unrolled RNN and identify parameter sharing.
- Track shapes of $U, W, V, \mathbf x_t, \mathbf s_t, \mathbf y_t$.
- Perform a short RNN forward pass numerically, including tanh, logits, and softmax.
- Explain many-to-one, one-to-many, and many-to-many supervision patterns.
- Explain BPTT as ordinary backprop on the unrolled temporal graph.
- Derive or recognize the hidden-state gradient recurrence and parameter-gradient sums.
- Explain vanishing/exploding gradients using repeated Jacobian/eigenvalue products.
- State and interpret LSTM gates and the cell-state equation.
- State and interpret GRU reset/update gates and key edge cases.
- Explain numerically why the GRU carry path can preserve gradients much better than a vanilla RNN.

:::cap
End of RNN scope. Transformers begin after this point in the professor’s Chapter 5 and are intentionally not included here.
:::

## 5.2.12 Quick Reference

|{stack}
| Concept | Formula / rule | Remember |
|---|---|---|
| **Sequence** | $\mathbf x_{1:T} = (\mathbf x_1, \dots, \mathbf x_T)$ | order is information |
| **Vanilla RNN** | $\mathbf a_t = U\mathbf x_t + W\mathbf s_{t-1} + \mathbf b_s$, $\mathbf s_t = \phi(\mathbf a_t)$, $\mathbf y_t = V\mathbf s_t + \mathbf b_y$ | same $U, W, V$ every step |
| **Shapes** | $U: d_s\times d_x$, $W: d_s\times d_s$, $V: d_y\times d_s$ | parameters don’t grow with $T$ |
| **Patterns** | one-to-many, many-to-one, many-to-many | captioning, sentiment, translation |
| **Shift matrix** | $SZ = [\mathbf 0, \mathbf s_1, \dots, \mathbf s_{T-1}]$; $S = \phi(UX + WSZ + \mathbf b_s\mathbf 1^T)$ | delay by one step |
| **Cost** | $O(T(d_sd_x + d_s^2 + d_yd_s))$ time, $O(Td_s)$ memory | sequential in $t$ |
| **One-hot input** | $U\mathbf x_t$ = one column of $U$ | H$\to$E$\to$L$\to$L: $\ell_1 = 1.753711$ |
| **State / preact. gradient** | $\mathbf g_t = \partial L/\partial\mathbf s_t$,  $\boldsymbol\delta_t = \mathbf g_t\odot\phi'(\mathbf a_t)$ | multiply by $\phi'$ before $U, W$ |
| **BPTT recurrence** | $\mathbf g_t = V^T\mathbf r_t + W^T\boldsymbol\delta_{t+1}$, $\boldsymbol\delta_{T+1} = \mathbf 0$ | two routes out of $\mathbf s_t$ |
| **Shared gradients** | $\sum_t\boldsymbol\delta_t\mathbf s_{t-1}^T$, $\sum_t\boldsymbol\delta_t\mathbf x_t^T$, $\sum_t\boldsymbol\delta_t$, $\sum_t\mathbf r_t\mathbf s_t^T$ | sum over time |
| **Truncated BPTT** | backprop through the last $k$ steps only | compute compromise |
| **Gradient product** | $\prod_{k=t+1}^T\text{diag}(\phi'(\mathbf a_k))W$ | $(\alpha\rho(W))^{T-t}$ |
| **Vanish / explode** | $\alpha\rho(W) < 1$ / $> 1$ | clip for explode, gate for vanish |
| **LSTM** | $\mathbf c_t = F_t\odot\mathbf c_{t-1} + I_t\odot\tilde{\mathbf c}_t$, $\mathbf s_t = O_t\odot\tanh(\mathbf c_t)$ | 3 gates + cell highway |
| **GRU** | $\mathbf s_t = (1 - Z_t)\odot\mathbf s_{t-1} + Z_t\odot\tilde{\mathbf s}_t$ | 2 gates, one state |
| **GRU Jacobian** | $(1 - Z_t) + Z_t\tanh'(\cdot)W_hR_t$ | $Z_t$ small $\Rightarrow\approx1$ |
| **Worked example** | vanilla $0.2^9 = 5.12\times10^{-7}$; GRU $0.9^9 = 0.387$; $0.775$ | gradient highway |
