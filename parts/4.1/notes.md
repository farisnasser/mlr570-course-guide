:::plain
**The flow:** what a tree is $\to$ build the Play Tennis tree by hand $\to$ the three base cases $\to$ which feature to test? $\to$ entropy $\to$ information gain $\to$ choose the root $\to$ recurse $\to$ ID3 $\to$ continuous features $\to$ Gini $\to$ Tsallis $\to$ overfitting $\to$ pre-/post-pruning $\to$ cost-complexity pruning.
:::

:::add Added note
**How to read this part.** The order follows the class flow: first construct the Play Tennis tree by hand, then discover the stopping cases, then ask how the tree should choose features automatically. Every equation is tied back to the tennis example so the formulas don’t appear out of nowhere.
:::

## 4.1.1 What a Decision Tree Is

A decision tree is a supervised-learning model for both **classification and regression**. It represents prediction as a sequence of simple questions. Each **internal node** tests one feature, each outgoing **branch** corresponds to one possible answer to that test, and each **leaf** stores the final prediction.

:::def Key idea
A decision tree is essentially a **nested if-then-else program learned from data**.
:::

For classification with $d$ input features and $C$ classes, the tree represents a function

$$f: \mathbb R^d \to \{1, 2, \dots, C\}.$$

It is **non-parametric**: we do not assume a fixed functional form such as $\mathbf w^T\mathbf x + b$. Instead, the tree recursively partitions the input space into increasingly pure regions.

Decision trees are commonly used for classification (discrete labels), regression (continuous outputs), and interpretable rule extraction. To classify a new example $\mathbf x$:

1. Start at the root.
2. Evaluate the feature test at the current node.
3. Follow the branch corresponding to the observed feature value.
4. Continue until a leaf is reached; output the leaf label.

### The Play Tennis problem

We use the same dataset throughout the lecture. The target is **Tennis?** and the input features are Outlook, Temperature, Humidity, Wind.

| Day | Outlook | Temp | Humidity | Wind | Tennis? |
|---|---|---|---|---|---|
| 1 | Sunny | Hot | High | Weak | No |
| 2 | Sunny | Hot | High | Strong | No |
| 3 | Overcast | Hot | High | Weak | Yes |
| 4 | Rain | Mild | High | Weak | Yes |
| 5 | Rain | Cool | Normal | Weak | Yes |
| 6 | Rain | Cool | Normal | Strong | No |
| 7 | Overcast | Cool | Normal | Strong | Yes |
| 8 | Sunny | Mild | High | Weak | No |
| 9 | Sunny | Cool | Normal | Weak | Yes |
| 10 | Rain | Mild | Normal | Weak | Yes |
| 11 | Sunny | Mild | Normal | Strong | Yes |
| 12 | Overcast | Mild | High | Strong | Yes |
| 13 | Overcast | Hot | Normal | Weak | Yes |
| 14 | Rain | Mild | High | Strong | No |

The 14 samples contain

$$\text{Positive (Yes)} = \{3, 4, 5, 7, 9, 10, 11, 12, 13\}, \qquad \text{Negative (No)} = \{1, 2, 6, 8, 14\}.$$

So there are **9 positive and 5 negative** examples.

## 4.1.2 Building the Tree by Hand: Follow the Samples

At first, the lecture gives us the order of features so that we can understand the mechanics before worrying about how the order is chosen:

- Start with Outlook.
- If Outlook = Sunny, test Temperature.
- If Outlook = Rain, test Wind.
- On unresolved Sunny branches, use Humidity before Wind.

:::add Intuition
The easiest way to build a tree is not to think abstractly about nodes. At every branch, **carry the actual day numbers** that survive the previous tests. If a branch contains only Yes samples, stop with a Yes leaf. If it contains only No samples, stop with a No leaf. If it contains both, another question is needed.
:::

### Root split: Outlook

Outlook has three possible values:

$$\begin{aligned} \text{Sunny}: &\ \{1, 2, 8, 9, 11\} && 2\text{ Yes},\ 3\text{ No},\\ \text{Overcast}: &\ \{3, 7, 12, 13\} && 4\text{ Yes},\ 0\text{ No},\\ \text{Rain}: &\ \{4, 5, 6, 10, 14\} && 3\text{ Yes},\ 2\text{ No}. \end{aligned}$$

Immediately, the Overcast branch is **pure**:

$$\text{Outlook} = \text{Overcast} \Rightarrow \textbf{Yes}.$$

Sunny and Rain are mixed, so they must be split again.

### Sunny branch: Temperature first

Within the Sunny subset $\{1, 2, 8, 9, 11\}$:

$$\begin{aligned} \text{Hot}: &\ \{1, 2\} && 0\text{ Yes},\ 2\text{ No} \Rightarrow \text{No},\\ \text{Cool}: &\ \{9\} && 1\text{ Yes},\ 0\text{ No} \Rightarrow \text{Yes},\\ \text{Mild}: &\ \{8, 11\} && 1\text{ Yes},\ 1\text{ No} \Rightarrow \text{still mixed}. \end{aligned}$$

For the Mild branch we test Humidity:

$$\text{Day 8: High} \Rightarrow \text{No}, \qquad \text{Day 11: Normal} \Rightarrow \text{Yes}.$$

So the Mild branch becomes perfectly separated by Humidity.

### Rain branch: Wind

Within the Rain subset $\{4, 5, 6, 10, 14\}$:

$$\begin{aligned} \text{Weak}: &\ \{4, 5, 10\} && 3\text{ Yes},\ 0\text{ No} \Rightarrow \text{Yes},\\ \text{Strong}: &\ \{6, 14\} && 0\text{ Yes},\ 2\text{ No} \Rightarrow \text{No}. \end{aligned}$$

### The complete hand-built tree

:::fig hand-tree
:::

:::def Key idea
A tree is built **recursively**. Each branch creates a smaller dataset. On that smaller dataset we repeat exactly the same question: “Are the samples pure? If not, what feature should we test next?”
:::

## 4.1.3 When Do We Stop? The Three Base Cases

The recursive construction must eventually stop. The lecture gives three base cases.

:::def Result
**Base case 1:** all remaining samples belong to one class. Create a leaf with that class label.

**Base case 2:** no features remain, but the samples are still mixed. Return the **majority class** among the current samples (a random decision is another possible fallback; majority vote is the lecture’s choice).

**Base case 3:** no samples remain for a branch value. Return the **majority class of the parent** node.
:::

### Base case 1: pure branch

We already saw this repeatedly:

$$\text{Outlook} = \text{Overcast} \Rightarrow 4\text{ Yes},\ 0\text{ No} \Rightarrow \text{Yes}.$$

The same happened for Sunny/Hot, Sunny/Cool, Rain/Weak, and Rain/Strong.

### Base case 2: no features left

The lecture extends the 14-day dataset with three additional examples:

| Day | Outlook | Temp | Humidity | Wind | Tennis? |
|---|---|---|---|---|---|
| 15 | Sunny | Mild | High | Weak | No |
| 16 | Sunny | Mild | High | Weak | Yes |
| 17 | Sunny | Mild | High | Strong | Yes |

Follow the branch

$$\text{Sunny} \to \text{Mild} \to \text{High} \to \text{Wind}.$$

At Wind = Weak, the remaining examples are days 8, 15, 16:

$$\{8: \text{No},\ 15: \text{No},\ 16: \text{Yes}\}.$$

The set is mixed, but all features have already been used. We cannot split further. Majority class is No:

$$2\text{ No} > 1\text{ Yes} \Rightarrow \boxed{\text{No}}$$

At Wind = Strong, day 17 is Yes, so that branch is a Yes leaf.

:::ml Why this matters
This case explains why “keep splitting until pure” is not always possible. Days 8, 15 and 16 have **identical features but different labels**: the input attributes may simply not contain enough information to deterministically separate the remaining labels. That leftover disagreement is noise the tree can never remove.
:::

### Base case 3: no samples left

Now use the modified dataset containing the original 14 days plus

$$15: (\text{Sunny},\ \text{Hot},\ \text{High},\ \text{Weak},\ \text{No}).$$

The lecture follows one branch only:

$$\text{Temp} = \text{Hot} \to \text{Wind} = \text{Weak} \to \text{Humidity} = \text{High} \to \text{Outlook}.$$

At the Outlook node, the remaining examples are:

$$\begin{aligned} \text{Sunny}: &\ \{1, 15\} && \text{both No},\\ \text{Overcast}: &\ \{3\} && \text{Yes},\\ \text{Rain}: &\ \varnothing && \text{no samples at all}. \end{aligned}$$

Sunny becomes No and Overcast becomes Yes. But what should happen for Rain, a feature value for which no training example survived this path?

Go back to the parent node. Just before testing Outlook, the parent contained days 1, 3, 15:

$$1\text{ Yes},\ 2\text{ No}.$$

The parent majority is No, so the empty Rain branch receives No:

$$\text{No samples for Rain} \Rightarrow \text{parent majority} \Rightarrow \text{No}.$$

:::add Intuition
**Base case 2** asks: “I still have samples, but no questions left. What label best represents them?”

**Base case 3** asks: “I have a possible branch, but no training examples ever reached it. What label should I inherit?”
:::

## 4.1.4 The Real Problem: Which Feature Should We Test?

So far the feature order was handed to us. In a real learning algorithm, it is not known.

Ideally, we would search over all possible feature orders and choose the order that yields the smallest/best tree. That combinatorial search is too expensive. **ID3** (Iterative Dichotomiser 3) therefore uses a **greedy** strategy: at every node, choose the feature that gives the biggest **immediate** reduction in uncertainty, without planning all future splits.

:::def Key idea
At each node, ask: “Which feature tells me the most about the class **right now**?”
:::

This requires two ingredients:

1. a numerical measure of uncertainty **before** the split,
2. the expected uncertainty **after** the split.

Their difference is the **information gain**.

## 4.1.5 Shannon Entropy: Measuring Uncertainty

For a class distribution with probabilities $P(c_1), \dots, P(c_k)$, Shannon entropy is

:::def Shannon entropy
$$H = -\sum_{i=1}^k P(c_i)\log_2 P(c_i)$$

(measured in **bits** because the logarithm is base 2).
:::

For binary classification with positive-class probability $p$ and negative-class probability $1 - p$:

$$\boxed{H(p) = -p\log_2p - (1 - p)\log_2(1 - p)}$$

In probability language (§1.2.2) entropy is just an expectation: $H = E[-\log_2 P(c)]$, the average “surprise” of the label.

### Why this formula behaves like uncertainty

If all samples belong to one class, say $p = 1$:

$$H = -1\log_2(1) - 0\log_2(0) = 0.$$

(using the convention $0\log_20 = 0$). There is **no uncertainty**: the next label is completely predictable.

If classes are balanced, $p = 0.5$:

$$H = -0.5\log_2(0.5) - 0.5\log_2(0.5) = 1.$$

This is **maximum uncertainty** for a binary label.

:::fig entropy-curve
:::

### Coin analogy

- Coin that always lands Heads: $P(H) = 1$, $P(T) = 0$ $\Rightarrow$ $H = 0$.
- Fair coin: $P(H) = P(T) = 0.5$ $\Rightarrow$ $H = 1$ bit.
- 99% Heads, 1% Tails: $H\approx0.08$ bits $\Rightarrow$ very low uncertainty.

### Information theory / compression intuition

Entropy also describes how much information is needed, on average, to specify an outcome. Predictable sources have low entropy and are easier to compress losslessly. A grayscale image whose pixel values are concentrated in a narrow range (for example, mostly around 80–100 rather than spread evenly over 0–255) has lower uncertainty than an image whose intensities are broadly distributed.

:::add Intuition
Entropy is not “how many samples do I have?” It is “how **mixed** are their labels?” A node with 100 Yes and 0 No has entropy 0, while a node with 5 Yes and 5 No has entropy 1.
:::

## 4.1.6 Information Gain: How Much Did a Feature Help?

Let the node contain $p$ positive and $n$ negative samples. Before splitting:

$$I_{\text{before}} = I\Big(\frac{p}{p+n},\ \frac{n}{p+n}\Big).$$

Suppose a candidate feature creates $k$ branches. Branch $i$ contains $p_i$ positives and $n_i$ negatives. The expected entropy after splitting is the **weighted average**

$$I_{\text{after}} = \sum_{i=1}^k\frac{p_i + n_i}{p + n}\,I\Big(\frac{p_i}{p_i + n_i},\ \frac{n_i}{p_i + n_i}\Big),$$

and

:::def Information gain
$$\text{InfoGain} = I_{\text{before}} - I_{\text{after}}$$

Choose the feature with the **largest** information gain.
:::

:::ml Why this matters
**Why the weights $\frac{p_i + n_i}{p + n}$?** A large branch should count more than a tiny branch. If 90% of the data remains highly uncertain and only 10% becomes pure, the split should not be judged as if the two branches were equally important. (Same idea as the law of total expectation, §1.2.8: overall = weighted average of subgroups.)
:::

Information gain is exactly the **mutual information** $I(X_j; y)$ from feature selection (§2.1.9): how much knowing the feature reduces uncertainty about the label. A decision tree is doing filter-style feature ranking at every node.

## 4.1.7 Full Feature-Selection Example: Choose the Root

The full tennis dataset has 9 Yes and 5 No:

$$H_{\text{before}} = -\frac{9}{14}\log_2\frac{9}{14} - \frac{5}{14}\log_2\frac{5}{14} \approx 0.940.$$

This same $H_{\text{before}}$ is used for every candidate root feature because the parent dataset is the same.

### Candidate 1: Outlook

Outlook partitions the data as

$$\text{Sunny}: 2Y, 3N\ (5 \text{ samples}), \qquad \text{Overcast}: 4Y, 0N\ (4 \text{ samples}), \qquad \text{Rain}: 3Y, 2N\ (5 \text{ samples}).$$

Subset entropies:

$$\begin{aligned} H_{\text{Sunny}} &= -\tfrac25\log_2\tfrac25 - \tfrac35\log_2\tfrac35 \approx 0.971,\\ H_{\text{Overcast}} &= -1\log_2(1) - 0\log_2(0) = 0,\\ H_{\text{Rain}} &= -\tfrac35\log_2\tfrac35 - \tfrac25\log_2\tfrac25 \approx 0.971. \end{aligned}$$

Expected entropy after testing Outlook:

$$H_{\text{after}} = \frac{5}{14}(0.971) + \frac{4}{14}(0) + \frac{5}{14}(0.971) \approx 0.694.$$

Therefore

$$\boxed{\text{Gain(Outlook)} = 0.940 - 0.694 = 0.247}$$

### Candidate 2: Humidity

$$\text{High}: 3Y, 4N, \qquad \text{Normal}: 6Y, 1N.$$

$$H_{\text{High}}\approx0.985, \qquad H_{\text{Normal}}\approx0.592.$$

$$H_{\text{after}} = \frac{7}{14}(0.985) + \frac{7}{14}(0.592) \approx 0.789, \qquad \text{Gain(Humidity)} = 0.940 - 0.789 = 0.151.$$

### Candidate 3: Wind

$$\text{Weak}: 6Y, 2N, \qquad \text{Strong}: 3Y, 3N.$$

$$H_{\text{Weak}}\approx0.811, \qquad H_{\text{Strong}} = 1.$$

$$H_{\text{after}} = \frac{8}{14}(0.811) + \frac{6}{14}(1) \approx 0.892, \qquad \text{Gain(Wind)} = 0.940 - 0.892 = 0.048.$$

### Candidate 4: Temperature

$$\text{Hot}: 2Y, 2N, \qquad \text{Mild}: 4Y, 2N, \qquad \text{Cool}: 3Y, 1N.$$

$$H_{\text{Hot}} = 1, \qquad H_{\text{Mild}}\approx0.918, \qquad H_{\text{Cool}}\approx0.811.$$

$$H_{\text{after}} = \frac{4}{14}(1) + \frac{6}{14}(0.918) + \frac{4}{14}(0.811) \approx 0.911, \qquad \text{Gain(Temp)} = 0.940 - 0.911 = 0.029.$$

### Compare all root candidates

:::fig root-gains
:::

:::def Result
Outlook has the largest information gain, so ID3 selects **Outlook as the root**.
:::

:::viz id3 | Click a node, then a feature to split it on. The bars are the live information gains; “run ID3 to the end” always takes the largest.
:::

## 4.1.8 Recursive Information Gain: Continue the Tree

After choosing Outlook, each branch becomes a new, smaller learning problem.

### Outlook = Sunny

Sunny contains 5 examples:  $2Y, 3N \Rightarrow H_{\text{before}} = 0.971$. Remaining features: Humidity, Wind, Temperature.

| Split on | Children | $H_{\text{after}}$ | Gain |
|---|---|---|---|
| **Humidity** | High: $0Y,3N$ ($H = 0$);  Normal: $2Y,0N$ ($H = 0$) | $\frac35(0) + \frac25(0) = 0$ | $\mathbf{0.971}$ |
| **Wind** | Weak: $1Y,2N$ ($H\approx0.918$);  Strong: $1Y,1N$ ($H = 1$) | $\frac35(0.918) + \frac25(1) = 0.951$ | $0.020$ |
| **Temperature** | Hot: $0Y,2N$ (0);  Mild: $1Y,1N$ (1);  Cool: $1Y,0N$ (0) | $\frac25(0) + \frac25(1) + \frac15(0) = 0.4$ | $0.571$ |

Humidity is **perfect separation**: High $\Rightarrow$ No, Normal $\Rightarrow$ Yes. Comparison:

$$\text{Gain(Humidity)} = 0.971 > \text{Gain(Temp)} = 0.571 > \text{Gain(Wind)} = 0.020.$$

So Sunny splits on **Humidity**. (A gain equal to $H_{\text{before}}$ always means perfect separation: nothing uncertain is left.)

### Outlook = Overcast

All four examples are Yes:  $4Y, 0N \Rightarrow H = 0$. No more splitting is needed:

$$\text{Outlook} = \text{Overcast} \Rightarrow \text{Yes}.$$

### Outlook = Rain

Rain contains 5 examples:  $3Y, 2N \Rightarrow H_{\text{before}} = 0.971$.

| Split on | Children | $H_{\text{after}}$ | Gain |
|---|---|---|---|
| **Wind** | Weak: $3Y,0N$;  Strong: $0Y,2N$ (both $H = 0$) | $0$ | $\mathbf{0.971}$ |
| **Humidity** | High: $1Y,1N$ ($H = 1$);  Normal: $2Y,1N$ ($H\approx0.918$) | $\frac25(1) + \frac35(0.918) = 0.951$ | $0.020$ |
| **Temperature** | Mild: $2Y,1N$ ($0.918$);  Cool: $1Y,1N$ ($1$);  Hot absent | $\frac35(0.918) + \frac25(1) = 0.951$ | $0.020$ |

Therefore

$$\text{Gain(Wind)} = 0.971 \gg \text{Gain(Humidity)} = \text{Gain(Temp)} = 0.020,$$

and Weak $\Rightarrow$ Yes, Strong $\Rightarrow$ No.

:::def Key idea
The original hand-built tree is now justified automatically: Outlook is selected first, then Humidity for Sunny and Wind for Rain. **Information gain recovered the useful feature order from the data.**
:::

Notice the learned tree is even *smaller* than the hand-built one: on the Sunny branch, Humidity alone finishes the job, so Temperature is never needed.

:::fig id3-tree
:::

## 4.1.9 ID3 as an Algorithm

The lecture’s logic can be summarized as the following recursive procedure.

:::def ID3 recursion
1. If all current samples have the same label, return that label as a leaf.
2. If no features remain, return the current majority label.
3. For every remaining feature, compute information gain.
4. Choose the feature with maximum gain and create a decision node.
5. For every possible value of that feature:
   - form the corresponding subset,
   - if the subset is empty, attach the parent majority label,
   - otherwise call ID3 recursively on that subset with the chosen feature removed.
:::

The algorithm is **greedy**: the best immediate split is chosen at each step. It does **not** guarantee the globally smallest possible tree.

## 4.1.10 Continuous / Real-Valued Features

Categorical features such as Outlook have a small number of named values. A real-valued feature such as temperature could take infinitely many values, so creating one branch per unique number would be impractical and would overfit.

### Three discretization strategies

- **Fixed discretization:** define bins in advance, e.g. $T < 15^\circ$C, $15 \le T \le 25^\circ$C, $T > 25^\circ$C. Simple, but boundaries may be arbitrary and information may be lost (the equal-width binning from §2.1.6).
- **Multi-way splits:** create several ranges simultaneously. Flexible, but can produce many tiny noisy branches.
- **Binary threshold split (preferred):**
   $$x_j \le \theta \quad\text{vs.}\quad x_j > \theta.$$
   This preserves interpretability and works for classification and regression trees.

### How to choose the threshold

For a continuous feature:

1. Sort the examples by that feature value.
2. Examine adjacent, distinct values.
3. Only when the adjacent class labels **differ**, create the midpoint candidate
   $$\theta_i = \frac{x_i + x_{i+1}}{2}.$$
4. For each candidate threshold, split into left/right groups and compute
   $$I_{\text{after}}(\theta) = \frac{n_{\text{left}}}{n}I_{\text{left}} + \frac{n_{\text{right}}}{n}I_{\text{right}}.$$
5. Choose the threshold maximizing
   $$\text{Gain}(\theta) = I_{\text{before}} - I_{\text{after}}(\theta).$$

### Temperature example

:::cols
:::col
| Sample | Temp ($^\circ$C) | Tennis? |
|---|---|---|
| 1 | 20.0 | Yes |
| 2 | 20.6 | Yes |
| 3 | 21.1 | Yes |
| 4 | 21.7 | No |
| 5 | 22.0 | No |
:::
:::col
:::fig threshold-line
:::
:::

:::

Between 20.0 (Yes) and 20.6 (Yes), labels are identical, so there is no useful class transition to test. Between 21.1 (Yes) and 21.7 (No), the labels differ, so a candidate threshold is

$$\theta = \frac{21.1 + 21.7}{2} = 21.4^\circ\text{C}.$$

The tree evaluates the information gain of every valid candidate and picks the best one. Here there is only one label change, and it splits the five days perfectly, so the gain is the full $H_{\text{before}} = H(3/5) \approx 0.971$.

:::viz threshold | Drag $\theta$ along the temperatures. The gain only changes when $\theta$ crosses a sample, and it peaks at the one midpoint where the label changes.
:::

:::add Intuition
A threshold such as $T \le 21.4^\circ$C is a simple **axis-aligned cut**. Repeated cuts on different features create increasingly complex, nonlinear regions even though every individual split is simple.
:::

:::fig axis-cuts
:::

## 4.1.11 Alternative Split Criterion: Gini Impurity

ID3 uses Shannon entropy. CART commonly uses the **Gini impurity**:

:::def Gini impurity
$$\text{Gini}(t) = 1 - \sum_{i=1}^C p_i^2$$

For binary classification:  $\text{Gini}(p) = 1 - p^2 - (1 - p)^2 = 2p(1 - p)$.
:::

Interpretation:

- Gini $= 0$ when a node is pure.
- It is maximal when classes are equally represented.
- It can be interpreted as the expected probability of misclassification if a label were randomly assigned according to the node’s class distribution.

The last point in numbers: pick a random sample (class $i$ with probability $p_i$) and guess a random label from the same distribution. You are right with probability $\sum_ip_i^2$, so you are wrong with probability $1 - \sum_ip_i^2$.

:::ex Play Tennis root with Gini
$p = 9/14$:  $\text{Gini} = 1 - (9/14)^2 - (5/14)^2 = 1 - 0.413 - 0.128 \approx 0.459$, compared with entropy $0.940$. Different scale, same job: both say “fairly mixed”.
:::

:::fig gini-entropy
:::

The lecture notes emphasize that both curves encode the same qualitative notion: pure nodes have low impurity; balanced nodes have high impurity. At $p = 0.5$, $H = 1$ while Gini $= 0.5$. The notes also give local expansions around $p = 0.5$:

$$\text{Gini} \approx 0.5 - 2\epsilon^2, \qquad H \approx 1 - 2.885\epsilon^2, \qquad p = 0.5 + \epsilon.$$

(The Gini one is actually exact: $2(0.5 + \epsilon)(0.5 - \epsilon) = 0.5 - 2\epsilon^2$; the $2.885$ is $2/\ln2$.) The lecture also notes that Gini can slightly favor larger splits / attributes with many distinct values. Gini avoids logarithms and is computationally cheaper, which is one reason it is popular in CART and Random Forest implementations.

## 4.1.12 Further Reading: Tsallis Entropy Unifies Split Criteria

The lecture introduces **Tsallis entropy** as a generalized family:

$$\boxed{S_q(X) = \frac{1}{1 - q}\Big(\sum_{i=1}^Cp_i^q - 1\Big), \qquad q\in\mathbb R}$$

Special cases:

$$\lim_{q\to1}S_q(X) = -\sum_ip_i\log p_i = H(X),$$

so Shannon entropy is recovered as $q\to1$, while

$$S_2(X) = 1 - \sum_ip_i^2 = \text{Gini}(X).$$

(Check $q = 2$: $\frac{1}{1-2}\big(\sum p_i^2 - 1\big) = 1 - \sum p_i^2$. ✓)

:::viz impurity | Drag $p$ along the entropy curve; slide $q$ to move through the Tsallis family.
:::

The parameter $q$ changes how strongly different probabilities are weighted:

- $q < 1$: rare/minority events receive relatively more emphasis, often encouraging more balanced splits.
- $q > 1$: common/majority events dominate more strongly, encouraging more conservative splits.

The lecture uses this to show that ID3-style entropy, CART-style Gini, and related criteria can be viewed inside **one broader family**. It cites Y. Wang, C. Song, and S.-T. Xia, “Unifying the Split Criteria of Decision Trees Using Tsallis Entropy” (2016). The accompanying lecture figure shows that both classification accuracy and tree complexity (number of nodes) vary with $q$; there is **no universal best value**. Finding an optimal $q$ is dataset-dependent and remains an active research question in interpretable machine learning.

## 4.1.13 Overfitting in Decision Trees

If a tree is allowed to grow until every training leaf is perfectly pure, training error can approach zero. That sounds ideal, but the tree may be **memorizing noise** and rare exceptions rather than learning stable structure (§2.3.2).

Typical signs:

- unnecessarily deep trees with many tiny branches,
- large structural changes caused by a small number of noisy/mislabeled examples,
- near-perfect training accuracy but substantially lower test accuracy.

In the Play Tennis setting, even one mislabeled example such as

$$(\text{Overcast},\ \text{Mild},\ \text{High},\ \text{Strong},\ \text{No})$$

would force extra branches into a region that was previously perfectly pure.

:::add Intuition
A decision tree partitions feature space into axis-aligned regions. Overfitting means carving the space into **too many small rectangles** that explain individual training points rather than broad patterns.
:::

:::fig prune-overfit
:::

:::viz depth | Slide the maximum depth. Each split is a real Gini-best axis-aligned cut on the 150 training points.
:::

## 4.1.14 Pre-Pruning: Stop Before the Tree Becomes Too Complex

**Pre-pruning** (early stopping) prevents further splitting when the expected benefit is too small. Typical criteria:

- maximum depth,
- minimum number of samples in a node,
- minimum information gain $< \epsilon$,
- minimum validation-error reduction.

**Advantages:** lower variance and computational cost; smaller, easier-to-interpret trees.\
**Disadvantages:** can stop too early and underfit; sensitive to the chosen thresholds/stopping hyperparameters.

:::def Key idea
Pre-pruning asks: “Is this split worth making **right now**?”
:::

## 4.1.15 Post-Pruning: Grow First, Simplify Later

**Post-pruning** allows the full tree to grow, then removes subtrees that do not improve performance on unseen data.

**Reduced-error pruning** procedure:

1. Grow the full tree.
2. Reserve a validation set (or use cross-validation, §2.3.3).
3. For an internal node, temporarily replace its entire subtree by one leaf predicting the majority class.
4. Compare validation error before and after pruning: $E_{\text{before}}$, $E_{\text{after}}$.
5. If
   $$E_{\text{after}} \le E_{\text{before}},$$
   permanently prune the subtree.
6. Work bottom-up until no further useful pruning is possible.

Equivalently in accuracy form:  $A_{\text{after}} \ge A_{\text{before}} \Rightarrow$ prune. (Ties go to pruning: if the smaller tree is just as good, keep the smaller tree.)

### Why post-pruning can beat aggressive pre-pruning: XOR

For XOR,

$$y = x_1 \oplus x_2.$$

The four binary patterns are

$$(0,0)\to0, \qquad (0,1)\to1, \qquad (1,0)\to1, \qquad (1,1)\to0.$$

:::cols
:::col
Each feature by itself is uninformative at the root: one split does not reduce impurity. Split on $x_1$: the $x_1 = 0$ side has $\{0, 1\}$ and the $x_1 = 1$ side has $\{1, 0\}$, both still 50/50, so

$$\text{Gain}(x_1) = 1 - \big(\tfrac12(1) + \tfrac12(1)\big) = 0.$$

A pre-pruning rule that stops whenever the immediate gain is zero can therefore stop too early. But a deeper tree that uses both variables represents XOR perfectly.
:::
:::col
:::fig xor-split
:::
:::

:::

:::ml Why this matters
This is a concrete limitation of greedy early stopping: a split that looks useless by itself may unlock a very useful split one level later.
:::

## 4.1.16 Pre-Pruning vs. Post-Pruning

|  | Pre-pruning | Post-pruning |
|---|---|---|
| **When?** | During tree growth | After a full/deep tree is built |
| **Speed** | Faster | More expensive |
| **Validation set** | Not necessarily required | Usually required |
| **Main risk** | Underfitting / missing useful future splits | Extra computation |
| **Typical outcome** | Smaller tree early | Often better generalization and robust simplification |

Modern tree implementations often combine ideas: allow substantial growth, but control complexity through penalties and pruning.

## 4.1.17 Cost-Complexity Pruning (CART)

CART formalizes pruning as **regularization**:

:::def Cost-complexity objective
$$R_\alpha(T) = R(T) + \alpha|T|$$
:::

Here

- $R(T)$ is validation misclassification rate (or MSE for regression),
- $|T|$ is the number of terminal leaves,
- $\alpha \ge 0$ is the complexity penalty.

The selected subtree is

$$T^* = \arg\min_TR_\alpha(T).$$

Interpretation:

$$\alpha\uparrow \;\Rightarrow\; \text{tree size is penalized more} \;\Rightarrow\; \text{smaller/simpler tree},$$

$$\alpha\downarrow \;\Rightarrow\; \text{complexity is cheaper} \;\Rightarrow\; \text{larger tree}.$$

:::ex Choosing between two subtrees
Subtree A: 8 leaves, error $0.10$.  Subtree B: 3 leaves, error $0.14$.

With $\alpha = 0.005$:  $R_\alpha(A) = 0.10 + 0.04 = 0.14$,  $R_\alpha(B) = 0.14 + 0.015 = 0.155$ $\Rightarrow$ keep A.

With $\alpha = 0.02$:  $R_\alpha(A) = 0.10 + 0.16 = 0.26$,  $R_\alpha(B) = 0.14 + 0.06 = 0.20$ $\Rightarrow$ keep B.

Same two trees; the penalty decides which complexity is worth paying for.
:::

:::add Intuition
This is the tree analogue of regularization in linear models: fit the data well, but pay a price for complexity (same shape as ridge, $\|\mathbf y - X\boldsymbol\beta\|^2 + \lambda\|\boldsymbol\beta\|^2$, §3.2.8). Small $\alpha$ usually means lower bias/higher variance; large $\alpha$ means higher bias/lower variance.
:::

:::add Added note
**Regression trees.** The same machinery predicts numbers instead of classes: a leaf predicts the **mean** target of its samples, and impurity is the variance / MSE in the node. A split is chosen to give the largest drop in weighted MSE — the same “before minus weighted after” recipe as information gain.
:::

## 4.1.18 Quick Reference

:::model The whole part in one flow
Start with a dataset at a node\
$\Downarrow$\
If a stopping condition holds, create a leaf\
$\Downarrow$  *otherwise*\
Measure node uncertainty (Entropy / Gini)\
$\Downarrow$\
Try candidate features / thresholds\
$\Downarrow$\
Choose the split with the largest impurity reduction\
$\Downarrow$\
Recurse on each child subset\
$\Downarrow$\
Control complexity with stopping / pruning
:::

|{stack}
| Concept | Formula / rule | Meaning |
|---|---|---|
| **Decision tree** | nested if-then-else learned from data | non-parametric; axis-aligned regions |
| **Base cases** | pure $\to$ leaf; no features $\to$ majority; no samples $\to$ parent majority | when the recursion stops |
| **Shannon entropy** | $H = -\sum_ip_i\log_2p_i$ | how mixed the labels are (bits) |
| **Binary entropy** | $H(p) = -p\log_2p - (1-p)\log_2(1-p)$ | 0 if pure, 1 at 50/50 |
| **Expected entropy** | $I_{\text{after}} = \sum_i\frac{n_i}{n}I_i$ | weighted by branch size |
| **Information gain** | $\text{Gain} = I_{\text{before}} - I_{\text{after}}$ | pick the largest; = mutual information |
| **ID3** | greedy, recursive, feature removed after use | not globally optimal |
| **Continuous threshold** | $\theta_i = \frac{x_i + x_{i+1}}{2}$ when adjacent labels differ | binary cut $x_j \le \theta$ |
| **Gini impurity** | $1 - \sum_ip_i^2$;  binary $2p(1-p)$ | CART; cheaper, no logs |
| **Tsallis** | $S_q = \frac{1}{1-q}(\sum p_i^q - 1)$ | $q\to1$: entropy; $q = 2$: Gini |
| **Pre-pruning** | stop on depth, min samples, gain $< \epsilon$ | fast; may underfit (XOR) |
| **Post-pruning** | prune if $E_{\text{after}} \le E_{\text{before}}$ on validation | grow, then simplify bottom-up |
| **Cost-complexity** | $R_\alpha(T) = R(T) + \alpha\vert T\vert $ | $\alpha\uparrow$: smaller tree |
