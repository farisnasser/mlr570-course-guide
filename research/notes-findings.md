# Things noticed in the notes PDF (nothing on the site was changed; Faris decides)

| Where | What the notes say | What the numbers give | Status |
|---|---|---|---|
| §1.1.4, orthogonal matrix example (PDF p. 14) | $Q=\frac{1}{\sqrt2}\begin{bmatrix}1&1\\-1&1\end{bmatrix}$ "rotates the plane by $45^\circ$" | it rotates **clockwise** by 45° ($Qe_1=(1,-1)/\sqrt2$, angle $-45^\circ$) | wording question, kept verbatim |
| §2.3.5, lecture examples table (PDF p. 75) | "High P, low R": TP 10, FN 40, FP 2 → F1 = **0.320** | $P=10/12=0.833$, $R=10/50=0.2$, $F_1=2PR/(P+R)=0.3226$ → **0.323** | kept verbatim; `scripts/check/2_3.py` prints it |
| §2.3.5, same table | "High R, low P": F1 = 0.666 | $0.6667$ (rounds to 0.667; 0.666 is truncated) | rounding only, kept verbatim |
| §4.1.7, Candidate 2: Humidity (PDF p. 128) | $H_{\text{after}}\approx0.789$, Gain(Humidity) $=0.151$ (also in the §4.1.7 bar figure) | exact $H_{\text{after}}=0.78845$ → 0.788, Gain $=0.15184$ → **0.152** (0.151 comes from the rounded 0.985 and 0.592) | rounding only, ranking unchanged; kept verbatim; `scripts/check/4_1.py` prints it |
| §4.2.10, backward pass with numbers (PDF p. 157) | Stage B $\nabla_{W^{(2)}}L$ entries $\pm1.322$ | $0.8808\times1.5=1.3212$ → **1.321** | an error in the added worked example (not Faris's notes): fixed in the PDF and here |
| §5.2.2, compact matrix view (PDF p. 188) | lower-shift $Z$ with ones **below** the diagonal and $SZ=[\mathbf 0,\mathbf s_1,\dots,\mathbf s_{T-1}]$ | right-multiplying by that $Z$ gives $[\mathbf s_2,\dots,\mathbf s_T,\mathbf 0]$; the delay needs $SZ^T$ (ones above), or $ZS^T$ on row-stacked data | kept verbatim; an amber *Added clarification* box explains it; `scripts/check/5_2.py` prints it |
