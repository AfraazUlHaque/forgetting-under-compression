# LEARN.md — project ko interview mein defend karna seekho

Har phase ke baad ek section: kya banaya aur kyun, kaunse alternatives reject kiye, key code
explained, 5 interview questions with model answers, aur ek chhota exercise jo tumhe haath se
karna hai. Technical terms English mein hi rakhe hain.

---

## Phase 1 — Novelty check

### Kya kiya aur kyun
Research shuru karne se pehle check kiya ki yeh exact question kisi ne already answer to nahi kar
diya. arXiv, OpenReview, Semantic Scholar, Google Scholar par "unlearning + token merging / token
pruning / quantization / weight pruning" search kiya. Har paper ka arXiv abstract page khola aur
title, authors, claim verify kiya (fake citation = research integrity fail).

Result: sabse close kaam **LLMs mein quantization** ka hai (Zhang et al. 2024: 4-bit quantization
ke baad "forgotten" knowledge wapas aa jaata hai). **ViT + token merging + unlearning** ka combo
kisi ne test nahi kiya. Isliye question open hai.

### Alternatives jo reject kiye
- Sirf Google Scholar: recent arXiv preprints miss ho jaate. Multiple sources better.
- Paper ka sirf title dekh ke cite karna: galat claim cite hone ka risk. Isliye abstract khola.

### Key idea (code nahi, concept)
Quantization **weights** ko round karta hai. Token merging **weights ko touch nahi karta**, sirf
**tokens ki sequence** chhoti karta hai. Toh mechanism alag hai — isiliye yeh naya question hai.
"Forgetting That Sticks" paper kehta hai recovery isliye hoti hai kyunki unlearning ke updates
quantization bin se chhote hote hain. Agar yahi sach hai, to token merging mein recovery **nahi**
honi chahiye — yeh humara H0 ko support karne wala competing hypothesis hai. Achha interview point.

### Interview questions
1. **Q: Tumhara project novel kaise hai?**
   A: Prior work compression-vs-unlearning ko LLMs mein weight quantization ke through dekhta hai.
   Hum ViT mein inference-time token reduction dekhte hain, jo weights nahi balki computation graph
   (token count) badalta hai. Novelty check 2026-12-23 ko kiya, RELATED_WORK.md mein links hain.
2. **Q: Agar result null aaya (koi recovery nahi) to?**
   A: Woh bhi useful hai: matlab ToMe deploy karna unlearned ViT ke liye safe hai, aur yeh
   "updates bin se chhote" wali theory se consistent hai. Preregistration mein pehle se likha hai
   ki dono outcomes equally report honge.
3. **Q: Quantization aur token merging mein fundamental difference?**
   A: Quantization parameter space mein noise/rounding hai; token merging activation space mein
   information ko average karta hai. Same weights, different forward path.
4. **Q: Relearning attacks (fine-tuning se wapas laana) se yeh kaise alag hai?**
   A: Relearning ke liye training aur data chahiye. Humare case mein koi training nahi, koi data
   nahi — sirf ek deployment switch (efficiency setting).
5. **Q: Citations verify kaise kiye?**
   A: Har paper ka arXiv abs page khola, title/authors/claim match kiya. Jo khul nahi sakta, use
   hata dete — is baar sab 18 khul gaye.

### Exercise
RELATED_WORK.md mein se koi 2 papers lo aur ek line mein likho: "unke setup mein compression kya
hai, aur model kya hai". Phir socho: humara result unke result ko predict karta hai ya nahi?

---

## Phase 2 — Setup, data aur forget class choice

### Kya banaya
- Repo structure, configs (`configs/pilot.yaml`, `smoke.yaml`, `full.yaml` with `inherit`), seeding.
- **Fixed stratified split**: 50k train images se 45k train + 5k val, har class se exactly 50 val
  (split seed 0). `split_fingerprint` (hash) har run ke JSON mein jaata hai, taaki prove ho sake
  ki sab runs ne same split use kiya.
- **Bada surprise (data test ne pakda):** CIFAR-100 mein **byte-identical images** hain — 14
  groups train ke andar, jinme se 9 do alag labels ke saath (otter/seal, baby/girl), aur 10 test
  images bilkul train images jaisi. Matlab agar hum "otter" bhool rahe hain aur sirf label se
  filter karte, to Retrained model 3 otter photos "seal" label ke saath dekh leta. Fix: image
  content ka MD5 hash, aur hash se de-duplicate.
- **Forget class choice:** ImageNet head se measure kiya ki CIFAR class ImageNet mein already kitni
  "hai": `score = consistency × mean confidence`. Low score = ImageNet ko kam pata = cleaner
  experiment. Ek superclass se max ek class (taaki 3 classes alag type ki hon).

### Alternatives reject kiye
- Sirf label names compare karna: "mouse" ImageNet mein computer mouse hai! Names misleading hain,
  isliye measured score primary hai aur hand table sirf secondary.
- Random forget class: ImageNet overlap high ho sakta hai, confound badhta hai.
- Normal DataLoader with resize to 224 on CPU: Kaggle ke 4 CPU cores bottleneck ban jaate.
  Isliye poora CIFAR GPU par uint8 mein rakha aur augmentation + resize GPU par kiya.

### Key code (src/data.py, src/splits.py)
```python
def drop_hashes(idx, hashes, forbidden):
    return idx[~np.isin(hashes[idx], list(forbidden))]          # content se filter

def training_indices(splits, data, exclude_class):
    idx = drop_class(splits.train, data.y_train, exclude_class) # label se filter
    if exclude_class is None:
        return idx
    return drop_hashes(idx, data.h_train, forget_class_hashes(data, exclude_class))
```
- Pehli line: jin images ka hash `forbidden` set mein hai, unko hata do.
- `training_indices`: Retrained ke liye pehle label X hatao, phir har woh image jo kisi X image
  ke byte-for-byte barabar hai (chahe label kuch bhi ho).
- `make_splits` mein val se test-duplicates aur train se val/test-duplicates hatte hain, taaki
  test set sach mein "unseen" ho.

GPU augmentation (`DeviceBatches._augment`): reflect-pad 4 px, har image ke liye random (row, col)
offset, advanced indexing se 32×32 crop, aur 50% horizontal flip — sab ek batch operation mein.

### Interview questions
1. **Q: Validation set kyun, test set se tune kyun nahi?**
   A: Test se tune karoge to test number optimistic ho jaayega (selection bias). Test sirf final
   evaluation ke liye.
2. **Q: Duplicate images ka issue kaise mila aur kyun important hai?**
   A: Test likha jo content hash se check karta tha ki Retrained data mein X ki koi image na ho.
   Test fail hua. Investigation se pata chala CIFAR-100 mein cross-label duplicates hain. Agar fix
   na karte to "gold standard" Retrained model actually X dekh raha hota — poora NR metric biased.
3. **Q: Low ImageNet-overlap classes kyun?**
   A: Backbone ImageNet-pretrained hai. Agar X ImageNet mein hai, to Retrained bhi features mein X
   jaanta hai — "never seen" claim galat. Low overlap se confound kam hota hai (khatam nahi).
4. **Q: Stratified split kyun?**
   A: Har class ke 50 val images guarantee — chhote classes ka val estimate noisy na ho, aur forget
   class ke liye bhi exactly known val size ho.
5. **Q: Forget class ko Original ki val accuracy ke basis par filter kyun kiya?**
   A: Agar Original hi X ko achhe se nahi seekhta, to "forgetting" measure hi nahi ho sakta —
   forget accuracy pehle se low hogi.

### Exercise
`python -c` se CIFAR-100 load karo aur haath se gino: 'girl' class ki kitni train images kisi
dusri class ki image ke byte-identical hain. (Hint: `src.splits.image_hashes`.)

---

## Phase 3 — ToMe from scratch, unlearning, metrics, tests

### Kya banaya
1. **ToMe (bipartite soft matching)** — `src/tome.py`, official code copy kiye bina.
2. **Do controls/variants same token count par:** random merging (same number of merges, random
   partners) aur attention pruning (EViT-style: CLS jin tokens ko kam attend karta hai unhe drop).
3. **Token-reduced forward pass** — `src/models.py`: timm ke blocks ko manually chalaya taaki
   attention aur MLP ke beech merge ho sake.
4. **Unlearning:** gradient ascent, random labels, SalUn (+ merge-aware variant Phase 6 ke liye).
5. **Metrics:** forget/retain acc, logit margin, rank, linear probe, membership inference, aur
   **feature drift back to Original** (humara naya mechanism metric).
6. **Stats:** paired bootstrap, two-level bootstrap, Holm correction, pilot gate — sab pure numpy,
   unit-tested.
7. 42 tests — including **official ToMe se numerical match** (r = 4, 8, 16).

### Key code: bipartite merge (src/tome.py)
```python
a_m, b_m = metric[:, ::2], metric[:, 1::2]              # alternate tokens: set A, set B
scores = a_m_normed @ b_m_normed.transpose(-1, -2)       # cosine similarity A x B
scores[:, 0, :] = -torch.inf                             # CLS (A[0]) kabhi merge nahi hoga
best_score, best_b = scores.max(dim=-1)                  # har A token ka best B partner
order = best_score.argsort(dim=-1, descending=True)
src_idx = order[:, :r]                                   # top-r most similar A tokens merge honge
keep_idx = order[:, r:].sort(dim=-1).values              # baaki A tokens, original order mein
dst_idx = best_b.gather(1, src_idx)
xs = x * size                                            # size-weighted sum ke liye
xb = xb.scatter_add(1, dst_idx..., gather(xa, src_idx))  # A ko B mein add karo
sb = sb.scatter_add(1, dst_idx..., gather(sa, src_idx))  # sizes bhi add
new_x = cat([gather(xa, keep_idx), xb]) / new_size      # weighted average
```
Line-by-line logic:
- **Bipartite kyun?** Sab tokens ke beech full similarity O(N²) + clustering mehenga hai. A/B split
  mein ek A token ko sirf ek B mein merge karna hai — parallel, cheap, aur chains nahi bante.
- **Keys kyun (values nahi)?** Keys already "is token ke baare mein kya hai" summarize karte hain;
  ToMe paper ne keys ko best metric paaya. Heads par average.
- **`-inf` on row 0:** CLS token classification ke liye zaroori hai, use merge karna galat hoga.
- **Size-weighted average:** jo token pehle se 5 patches represent karta hai, use 5 ka weight.
- **Proportional attention** (`models.py`): attention logits mein `log(size)` add — merged token
  ko utna hi attention mass mile jitna uske saare original patches ko milta.
- **`torch.no_grad()` matching par:** pair choose karna discrete hai; gradient averaging ke through
  flow karta hai (merge-aware unlearning ke liye zaroori, test bhi hai).
- **Random control:** `scores` ko random numbers se replace — same count, random pairs. Agar ToMe
  aur random dono same recovery dein, to effect "similarity" ka nahi, sirf "tokens kam" ka hai.

### Key code: net recovery (src/stats.py)
```python
def net_recovery(u_r, u_0, t_r, t_0):
    return (mean(u_r) - mean(u_0)) - (mean(t_r) - mean(t_0))
```
Unlearned model ka change minus Retrained ka change. Compression ka general noise dono par lagta
hai, to subtract karne se cancel ho jaata hai (difference-in-differences jaisa).

### Interview questions
1. **Q: r=0 par tumhara forward timm ke barabar hai, kaise prove kiya?**
   A: Test `test_r0_matches_unmodified_timm`: same random weights, same input, `allclose(atol=1e-4)`.
   Aur r>0 par official ToMe ke saath match (test reference, CC BY-NC licence ki wajah se copy
   nahi kiya).
2. **Q: Late layers mein r cap kyun hota hai?**
   A: Bipartite matching mein max aadhe non-CLS tokens hi merge ho sakte: `r ≤ (N-1)//2`. r=16 par
   197 tokens 12 layers mein 5 tak nahi jaa sakte, to late layers capped hain — isliye actual
   tokens-per-layer aur GMACs report karte hain.
3. **Q: Image-level bootstrap full study mein kyun kaafi nahi?**
   A: 100 images ek hi (seed, class) experiment se aati hain; woh independent replications nahi.
   Real variation seeds aur classes ke beech hai, to pehle units resample, phir images (two-level).
4. **Q: Holm correction kyun?**
   A: 3 methods × 4 rates = 12 tests. Bina correction ke ek false positive ka chance bahut badh
   jaata. Holm, Bonferroni se kam conservative hai par family-wise error control karta hai.
5. **Q: SalUn kya karta hai?**
   A: Forget loss ka gradient magnitude dekh ke "salient" weights (top 50%) chunta hai, aur sirf
   unhe random-label training se update karta hai — baaki model untouched, retain accuracy bachti.

### Exercise
Kaagaz par 5 tokens lo: values [0, 1, 3, 5, 7], sizes [1, 2, 1, 1, 1], r = 1, aur token 2 ka best
match token 1 hai. Haath se naya token list aur sizes nikaalo. Phir `test_merge_is_size_weighted_average`
se match karo. (Answer: [0, 7, 5/3, 5] aur sizes [1, 1, 3, 1].)

## Phase 4 — Pilot aur gate (2026-12-24)

### Kya hua
Kaggle pe 2x T4 GPU par pilot chala (Version 3; Version 1-2 code bugs ki wajah se training se pehle
fail hue — dono PROGRESS.md mein likhe hain). Ek seed, ek forget class. Pehli auto class `lobster`
thi, lekin Original model ki validation accuracy us class par median se kam thi (76 < 86), to rule ke
hisaab se `palm_tree` li gayi. Ye "deviation" PREREGISTRATION.md mein date ke saath likha hai.

### Result ko kaise padhein
Saare numbers README ke RESULTS table mein hain (script `results/summary_pilot.json` se banata hai).
- **Net recovery (NR)** = merging se unlearned model ki X accuracy kitni badhi, minus Retrained
  model ki kitni badhi. Positive = bhoola hua class wapas aaya.
- **ToMe (primary):** NR har r par negative. Matlab token merging ne forgetting ko *undo nahi kiya*,
  balki thoda aur bhulwa diya. Gate rule ne isliye **NO-GO** diya.
- **Attention pruning (exploratory):** NR positive aaya. Lekin ye ek seed, ek class, 100 images par
  hai, aur pehle se primary hypothesis nahi tha — isliye ise "lead" maano, "finding" nahi.

### Seekhne wali baat
Preregistration ka fayda yahi hai: primary test fail hua to hum chupke se pruning ko "main result"
nahi bana sakte. Naya sawaal = naya preregistration + naya data (doosre seeds/classes).

### Exercise
README table mein ToMe r=12 ki row dekho: NR -7, CI [-12, -2]. CI mein 0 kyun nahi hai, aur iska
matlab "recovery nahi hua" se zyada strong kyun hai? (Hint: poora interval zero se neeche hai.)

## Phase 4b — Pruning pilot ka preregistration (2026-12-24)

### Kya badla aur kyun
ToMe pilot mein attention pruning ne bhoola hua class wapas laaya tha — lekin wo sirf ek "lead" tha.
Author ne decide kiya ki pruning ab primary sawaal hoga. Iske liye pehle `PREREGISTRATION_PRUNING.md`
likha aur commit kiya, *koi bhi naya run karne se pehle*. Usmein pehle se fix hai: hypothesis, primary
number (unlearned RL model, `prune`, r = 8), statistics, aur gate rule.

### Naya data kyun?
Jis data ne idea diya, usi data se idea "prove" karna circular hai. Isliye:
- seeds 1 aur 2 (seed 0 purane pilot ka tha),
- `palm_tree`, `lobster` aur poora *trees* superclass bahar — naye classes same automatic rule se.

### Naya control: random pruning
Agar attention pruning X ko wapas laata hai, to sawaal hai: kya *koi bhi* tokens hatane se aisa hota
hai? `random_prune` utne hi tokens random tareeke se hatata hai. H2 kehta hai: NR(prune) − NR(random
prune) > 0. Agar dono barabar hain, to "attention" wali baat galat hai — sirf tokens kam hona kaafi hai.

### Gate kaise kaam karta hai
GO tabhi jab chaaron sach hon: NR ≥ 5 points, NR ka 95% CI zero se upar, random pruning se difference
ka CI zero se upar, aur Original model 5 points se zyada retained accuracy na khoye. Code:
`src/decisions.py::primary_gate`, tests `tests/test_pure.py` mein.

### Exercise
Socho: agar result aaye "NR = +8, CI [+2, +14], lekin prune − random_prune = +1, CI [−4, +6]", to
verdict kya hoga aur paper mein kya likhoge? (Hint: Section 6 ka BORDERLINE case.)

### Pruning pilot ka result (2026-12-24)
Numbers README ke `PRUNING` block mein hain (script ne `results/pruning_pilot/` se banaye).
- Primary test (RL, attention pruning, r = 8): NR lagbhag +1 point, aur 95% CI mein 0 hai.
  Gate ne **NO-GO** diya. Matlab: pichhle pilot ka "+9 point" lead naye seeds/classes par wapas
  nahi aaya.
- Random pruning se compare kiya to attention pruning "behtar" dikha — lekin dhyaan se: random
  pruning ne unlearned model ki X accuracy ko Retrained se zyada *giraya*. Attention pruning ne X
  ko wapas nahi laaya; bas utna nahi giraya. Isliye sirf H2 pass hona kaafi nahi tha.
- r = 16 par RL curve upar jaata dikhta hai, lekin CI 0 ko touch karta hai aur ye pehle se test
  nahi tha. Ye phir ek naya "lead" hai, finding nahi.

### Seekhne wali baat
Ek seed par jo dikha (lead), wo naye data par aksar chhota ho jaata hai ya gayab ho jaata hai.
Isi liye preregistration + fresh data zaroori hai. Negative result bhi result hai — aur portfolio
mein "maine apne hi lead ko honestly test kiya" ek strong cheez hai.

### Exercise
Figure `figures/pruning_pilot_net_recovery_acc.png` dekho. SalUn ke liye random pruning aur random
merging dono NR ko bahut negative kyun karte hain? (Hint: SalUn model ki X accuracy r = 0 par
25% hai, Retrained ki 0% — kis model ke paas girne ke liye jagah hai?)

## Phase 8: Dono pilots ka write-up (2026-12-24)

### Kya kiya
- Paper (`paper/main.tex`) ab do preregistered pilots ki kahani hai: pehla ToMe pilot (NO-GO), phir
  uske exploratory "lead" (attention pruning) ka naya preregistered test (wo bhi NO-GO).
- Paper mein ek bhi number haath se nahi likha. `scripts/make_report.py` dono summary JSON padh kar
  `paper/numbers.tex` mein macros banata hai (jaise `\ppPruneRlEight` = pruning pilot, attention
  pruning, RL, r = 8) aur dono NR tables (`paper/table_tp.tex`, `paper/table_pp.tex`) bhi khud banata
  hai. LaTeX macro ke naam mein digit nahi aa sakta, isliye "Eight", "Sixteen" likha.
- `scripts/check_paper.py` ek chowkidar hai: agar paper mein koi macro undefined ho ya prose mein koi
  number typed ho, to fail karta hai.
- PDF Tectonic se bana (ek chhota LaTeX engine, jo zaroorat ke packages khud download karta hai).

### Negative result kaise likhte hain
1. Pehle saaf bolo kya test kiya aur gate ne kya kaha. Result ko "almost significant" jaise shabdon se
   sajao mat.
2. Jo exploratory tha usse exploratory hi bolo. r = 16 wala pruning curve ek "open lead" hai, finding nahi.
3. Batao ki pehla lead kyun dhokha de gaya: ek hi (seed, class) unit par image-level bootstrap sirf
   test images ka shor naapta hai, seed/class badalne ka shor nahi. Do-level bootstrap (units, phir
   images) zyada imaandaar CI deta hai.
4. "Floor effect" samjhao: Retrained ki X accuracy hamesha 0 hai, isliye NR neeche sirf utna ja sakta
   hai jitni unlearned model mein bachi hui X accuracy hai.

### Exercise
Paper ka Table 1 aur Table 2 saath rakho. ToMe pilot mein attention pruning ka r = 8 CI
[+4, +15] tha, pruning pilot mein [-1.5, +3.8]. Dono CIs overlap nahi karte. Iska matlab kya hai —
pehla CI galat tha, ya wo kisi aur sawaal ka jawab de raha tha? (Hint: pehla CI kis cheez ko
resample karta hai?)
