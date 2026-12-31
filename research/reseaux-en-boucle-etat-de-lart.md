# Réseaux en boucle : état de l'art, débats fin 2026 et proposition de protocole

*Recherche consolidée du 30 décembre 2026. Aucun entraînement n'a été lancé ; les durées et consommations mémoire indiquées pour notre machine restent des estimations.*

**Comment lire ce document.** Chaque fait renvoie à sa source. **[PDF lu]** indique un article téléchargé et vérifié directement dans le texte ou les tableaux. **[Vérifié en ligne]** signale une page API, un dépôt GitHub, un fil Hacker News ou un billet de blog lu en entier. **[Résumé seul]** signale un article vu uniquement via son résumé ou ses métadonnées arXiv. **[Extrait]** signale une source accessible seulement en extrait de recherche. **[Inférence]** indique notre propre raisonnement. Les numéros de page sont ceux des PDF.

---

## 1. Verdict et proposition concrète

### Sur l'idée de s'ancrer dans un article à domaine restreint

**Oui, à condition d'exiger des données réelles et un code propre.** S'appuyer sur un article précis donne un point de référence net pour la soutenance et rend la ligne de CV plus lisible. Mais les articles les plus viraux à domaine restreint en 2025-2026 portent sur des **puzzles synthétiques** (ARC-AGI, Sudoku, labyrinthes) et cumulent trois défauts rédhibitoires pour notre projet :

1. **Contrainte du cours.** L'énoncé demande une étude expérimentale « à partir de données réelles ». Les grilles ARC, les labyrinthes générés et Sudoku-Extreme sont synthétiques.
2. **Biais méthodologiques documentés.** Sur HRM et TRM, l'audit d'ARC Prize (août 2025) **[Vérifié en ligne]**, la reproduction `krychu/hrm` **[Vérifié en ligne]** et le ticket GitHub #18 de `TinyRecursiveModels` **[Vérifié en ligne]** montrent que le compteur « 7 M de paramètres » omet des `puzzle_embeddings` enregistrés comme buffers PyTorch (~876 406 × 512, soit **~435 M de poids entraînables**). Effacer `puzzle_id` fait chuter la précision à 0 %, et l'augmentation massive (300 à 1 000 permutations) porte l'essentiel du score.
3. **Code fragile ou archivé.** `SamsungSAILMontreal/TinyRecursiveModels` est temporairement archivé en lecture seule, et `sapientinc/HRM` souffre d'erreurs de compilation (`adam_atan2_backend`).

L'autre piste réelle souvent citée, **RD-ViT** ([2605.03999](https://arxiv.org/abs/2605.03999), IRM cardiaque ACDC), est également écartée comme ancre principale : le PDF ne donne pas d'URL de dépôt (le dépôt GitHub `zhiruizz/RD-ViT` appartient à un autre article) et le modèle empile cinq mécanismes couplés (matrice LTI, arrêt adaptatif spatial, LoRA par profondeur, MoE à 8 experts, tête de segmentation). Isoler l'effet de la boucle y serait confus à défendre à trois.

### Proposition recommandée : s'ancrer sur Looped ConvNeXt (`2612.37755`)

- **Article d'ancrage.** Yang, Moon et Bhattad, *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* ([arXiv:2612.37755](https://arxiv.org/abs/2612.37755), 22 décembre 2026) **[PDF lu]**, avec le dépôt officiel maintenu [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext) (46 étoiles, mis à jour le 30 décembre 2026) **[Vérifié en ligne]**.
- **Ancrage du débat.** Ce protocole transpose directement sur images réelles le conflit ouvert fin 2026 entre [Chen et al. (2609.19107)](https://arxiv.org/abs/2609.19107) et [Zeng et al. (2612.13385)](https://arxiv.org/abs/2612.13385) (la boucle régularise la répétition multi-époques) d'une part, et [Hotta et al. (2611.06206)](https://arxiv.org/abs/2611.06206) (sur 100 M de mots, 12 couches répétées 4 fois font 76,16 contre 70,80 pour 48 couches distinctes, mais 12 couches **sans boucle** font déjà 75,21, `p ≈ 0,12`) d'autre part.
- **Question précise.** *Dans un ConvNeXt V2 compact adapté de Yang et al. (2026), quand le nombre d'images réelles d'entraînement diminue, répéter un même bloc par étage bat-il des blocs distincts, et le gain éventuel vient-il du partage de poids ou simplement d'un plus petit nombre de paramètres ?*
- **Pourquoi c'est le meilleur compromis.** Code officiel propre avec préréglages `Atto`/`Nano`/`Tiny`, normalisation native LayerNorm + GRN (donc aucun piège de BatchNorm partagée dans la boucle), une seule hypothèse centrale facile à expliquer par les trois membres, et des diagnostics mécanistes sans réentraînement directement repris de [Ivars Grimalt (2612.06303)](https://arxiv.org/abs/2612.06303).

### Deux contre-propositions concrètes

1. **Contre-proposition 1 : ViT récurrent sur CIFAR-100 ([Training Crossroads, 2608.04879](https://arxiv.org/abs/2608.04879)) + Loop-μP ([2606.18524](https://arxiv.org/abs/2606.18524)).**
   - *Question.* Sur CIFAR-100 à différentes tailles d'entraînement `N`, la mise à l'échelle résiduelle `1/N` (Loop-μP), la réinjection de l'entrée `e = P(x)` et la supervision profonde (`bViT-ds`) corrigent-elles la perte de précision et l'effondrement en extrapolation (`0,658 -> 0,029` à 60 évaluations) d'un ViT en boucle étroit ?
   - *Atout.* Le protocole d'origine tient déjà dans moins de 2 Go de VRAM (`dim=256`, patch 4, 12 pas).
   - *Compromis.* Aucun dépôt officiel (environ 100 à 150 lignes de PyTorch à écrire), et les petits ViT sont structurellement pénalisés par leur faible largeur ([bViT, 2605.10661](https://arxiv.org/abs/2605.10661), tableau 1, p. 4).

2. **Contre-proposition 2 : boucle sur jeton CLS seul avec cache K/V ([LAST, 2610.01926](https://arxiv.org/abs/2610.01926)).**
   - *Question.* Faire une passe complète puis `R` passes sur le seul jeton `[CLS]` en figeant les clés et valeurs (`K/V`) bat-il une boucle sur tous les jetons et un modèle non bouclé de même profondeur quand `N` varie, et l'extrapolation à `R_test > R_train` tient-elle sans réentraînement ?
   - *Domaines réels.* Audio court (ESC-50, FMA-Small, SpeechCommands V2) ou transfert direct de l'architecture sur images réelles (CIFAR-100, EuroSAT).
   - *Atout.* Originalité plus forte : les auteurs de `2610.01926` notent eux-mêmes (p. 4) que chaque `R` a été entraîné séparément, laissant l'extrapolation de `R` ouverte.
   - *Compromis.* Pas de dépôt public à ce jour, et entraîner un AST de zéro sans préentraînement AudioSet demande davantage de réglage.

---

## 2. État de l'art (2013 à décembre 2026) et audit des sources

### 2.1 Audit de `sujets-tendances-ml.md`

Les 9 identifiants arXiv centraux cités dans [sujets-tendances-ml.md](/home/rayan768/Projects/ML/research/sujets-tendances-ml.md) (`2612.37755`, `2605.10661`, `2612.06303`, `2608.04879`, `2606.18524`, `2609.19107`, `2611.06206`, `2612.13385`, `2611.35712`) ont été vérifiés via `export.arxiv.org` et lus en PDF **[PDF lu]**. Les titres, dates, pages et chiffres cités correspondent tous aux articles originaux. Six précisions ou anomalies doivent toutefois être corrigées :

1. **`2605.10661` (bViT) sans code public.** Le PDF v2 (28 septembre 2026) laisse encore `Our code is available at [***]` (p. 4). Le dépôt GitHub `koala719/BViT` concerne un autre article de 2022 (*Broad Attention BViT*, `2202.06268`).
2. **`2610.24602` (ReSEViT) mal classé.** Cité dans la section 6 comme référence de la piste boucle, cet article est un ViT multi-sorties **sans partage de poids** entre étages.
3. **`2611.35712` (Minh Le et al.) couvre uniquement le texte.** La synthèse se limite explicitement au traitement du langage naturel (§1-2) et ne traite pas la vision. Son dépôt compagnon est [`ngocdaobao/Awesome-Looped-Transformers`](https://github.com/ngocdaobao/Awesome-Looped-Transformers) (140 étoiles), à ne pas confondre avec le catalogue vivant distinct [`Hoyant-Su/Looped-Transformers`](https://github.com/Hoyant-Su/Looped-Transformers) de Haoyang Su (671 articles, 168 dépôts, 77 poids Hugging Face).
4. **`2611.06206` (Hotta et al.) cumule deux facteurs.** L'écart `12×4` bouclé contre `12×1` non bouclé (+0,95 point BLiMP, `p ≈ 0,12` sur 3 graines) inclut aussi une réinjection persistante du texte d'entrée (`a=1`), limite reconnue par les auteurs (§7, p. 8).
5. **`2609.19107` (Chen et al.) distingue données fraîches et répétées.** Sur données neuves, la boucle décale la constante mais ne bat pas un modèle non bouclé ; elle gagne nettement sur **100 M de jetons répétés 10 époques** (§5, p. 11-12 ; annexe D.1, p. 41).
6. **Liens de dépôts cassés dans des articles voisins.** [Huginn (`2502.05171`)](https://arxiv.org/abs/2502.05171) pointe p. 2 vers `github.com/seal-rg/recurrentpretraining` (HTTP 404 ; le vrai dépôt est [`seal-rg/recurrent-pretraining`](https://github.com/seal-rg/recurrent-pretraining)). [RD-ViT (`2605.03999`)](https://arxiv.org/abs/2605.03999) ne donne pas d'URL GitHub en annexe B, et `zhiruizz/RD-ViT` appartient à un autre article.

### 2.2 Repères en vision, audio et imagerie médicale

**Fondations (2013-2022) [PDF lu].** [Eigen et al. (1312.1847)](https://arxiv.org/abs/1312.1847) montrent déjà que des convolutions `3×3` liées battent moins de profondeur jusqu'à `L=4..8`, perdent face aux poids distincts à largeur et profondeur égales, et font à peu près jeu égal à paramètres égaux (fig. 6-7, p. 7-8). [LruNet (1901.09615)](https://arxiv.org/abs/1901.09615) ajoute un mélange de canaux et une BatchNorm par itération (88,45 % contre 90,27 % non partagé sur CIFAR-10, tableaux 2-4, p. 3). [Savarese et Maire (1902.09701)](https://arxiv.org/abs/1902.09701) approchent un WideResNet non partagé sur CIFAR-10+ (4,01 % d'erreur contre 4,00 %, 12 M contre 36 M, tableau 1, p. 6). [MDEQ (2006.08656)](https://arxiv.org/abs/2006.08656) atteint 87,1 % ± 0,4 % sur CIFAR-10 sans augmentation avec 170 K paramètres contre 81,6 % ± 0,3 % pour un ResNet-18 réduit à 170 K (tableau 1, p. 7). [Schwarzschild et al. (2102.11011)](https://arxiv.org/abs/2102.11011) établissent la similarité CKA (0,843) entre itérations et couches distinctes, et [Bansal et al. (2202.05826)](https://arxiv.org/abs/2202.05826) corrigent le « overthinking » par la réinjection de l'entrée (*Recall*) et une perte progressive.

**Vision, 2025-2026 [PDF lu].**
- **Looped ConvNeXt (`2612.37755`, 22 déc. 2026).** Sur ImageNet-1K, à nombre de paramètres comparable, Looped ConvNeXt V2 bat Looped ViT-5 à chaque nombre de passes de 1 à 6 (81,53 % à 9,75 G FLOPs contre 79,50 % à 10,11 G, tableau 2, p. 5), en DINO 20-NN (67,72 % contre 66,66 %, tableau 5, p. 7) et en génération FID-50K (3,80 contre 4,67, tableau 6, p. 9). Boucler les étages profonds (3 et 4) réduit `ConvNeXt V2-Tiny` de 28,64 M à 11,87 M paramètres (`LC-11.9`, 80,95 % contre 82,1 %). À calcul et profondeur déroulée égaux, davantage de blocs distincts rapporte +1,06 à +2,77 points (tableau 4, p. 7).
- **bViT (`2605.10661`, mai/sept. 2026).** Un seul bloc répété 12 fois approche ViT-B quand il est large (`bViT-B` 77,9 % contre 78,9 %, 8,6 M contre 86,6 M, tableau 1, p. 4) et bat un ViT étroit de même taille en paramètres (77,9 % contre 74,7 %, tableau 4, p. 14). Quand il est étroit (`bViT-S`, `dim=384`), il perd **10,1 points** (68,1 % contre 78,2 %) que ni plus de passes (12 à 18) ni plus de têtes (6 à 48) ne rattrapent.
- **Training Crossroads (`2608.04879`, août 2026).** Sur CIFAR-100 (`dim=256`, patch 4, 200 époques, 3 graines), un ViT classique gagne à calcul égal et bViT gagne à paramètres égaux (fig. 2, p. 3). En extrapolation au-delà de l'horizon d'entraînement, bViT s'effondre (`0,658 -> 0,029 -> 0,017` à 12, 60 et 108 évaluations, tableau 2, p. 4).
- **Ivars Grimalt (`2612.06303`, déc. 2026).** Lier tous les étages d'un ConvNeXt-T donne 78,99 % (8,68 M, un essai) contre 81,76 % en moyenne non lié (-2,77 points, §4.1, p. 5). Sans réentraînement, une sonde utilisant l'étage 4 et la tête figés lit déjà **72,2 %** à `t=3/9` sur la version liée contre **32,5 %** sur la version non liée (§5, p. 8). Les incréments consécutifs ont un cosinus de **0,92** (lié) contre **0,13** (non lié) et **0,00** (blocs aléatoires).
- **reViT (`2610.12448`, oct. 2026).** Partage l'attention et combine `E` experts FFN dans l'espace des poids selon la profondeur normalisée : `E=4 reViT-B/16` (23,6 M) atteint 83,0 % sur ImageNet-1K contre 82,8 % pour DeiT III (86,6 M, tableau 1, p. 5).
- **Raptor (`2512.19941`, déc. 2025 / ICLR 2026).** Distiller un ViT-B entraîné en `k=2` blocs récurrents récupère 96 % de la précision linéaire DINOv2 et égalise CIFAR-100 (90,7 %).
- **LoopViT (`2602.02156`) et LoopSight (`2611.28575`).** Sur ImageNet-100 (100 époques de zéro, tableau 5, p. 8), `LoopSight` (4,0 M, 6×6) atteint 70,5 % contre 67,5 % pour `LoopViT` (3,5 M) et 58,6 % pour `ViT-Small` (22 M). Aucun contrôle non bouclé à 36 couches ni contrôle à 6 couches (`r=1`) n'est inclus.

**Audio, parole et imagerie médicale, 2026 [PDF lu].**
- **LAST (`2610.01926`, oct. 2026).** Sur AudioSet, `D=6, R=10` avec clés/valeurs audio mises en cache et boucle sur `[CLS]` seul (43,5 M, 28,2 GMACs) atteint **0,3450 mAP** contre 0,3379 mAP pour `D=12` séquentiel (86,1 M, 48,4 GMACs), alors que boucler **tous** les jetons s'effondre (`0,3247 -> 0,3099`). Ses caractéristiques figées battent `D=12` sur FMA-Small (50,9 % contre 43,5 %) et ESC-50 (85,7 % contre 84,1 %).
- **LARM (`2606.04678`, juin 2026).** Sur **LibriSpeech 100h**, un encodeur CTC bouclé `4×12` (7,7 M) obtient **11,34 % / 31,84 % WER** contre **26,78 % / 52,82 %** pour 4 blocs sans boucle (7,6 M) et **14,43 % / 37,23 %** pour 16 blocs distincts (28,9 M, tableau 1, p. 7). Sur **960h**, l'écart face à 16 blocs tombe à 4,59 % contre 4,79 % (-0,20 WER).
- **RD-ViT (`2605.03999`, mai 2026).** Sur IRM cardiaque ACDC (1 graine `42`), la version 2D bat un ViT standard à 10 % (Dice 0,774 contre 0,762) et 100 % (0,882 contre 0,872), mais la version 3D perd sur toute la courbe (-5,2 points à 10 %, -2,9 points à 100 %, tableau 4, p. 14).

### 2.3 Ce que montrent les données sur la rareté des données et la confusion des paramètres

Le résultat dépend de deux variables distinctes : la **répétition des données** (multi-époques) et le **nombre de paramètres uniques**.

| Régime ou test | Source | Observation clé |
|---|---|---|
| Texte répété 10 époques (100 M jetons) | [Chen et al., 2609.19107](https://arxiv.org/abs/2609.19107), §5, p. 11-12 **[PDF lu]** | La boucle est 2,2× plus efficace en calcul qu'un modèle non bouclé réglé en weight decay. Délier les boucles fait disparaître le gain. Sur 1 époque fraîche, `K` optimal reste à 1-2. |
| Trajectoires répétées jusqu'à 8× (MoE 700 B & 24 B) | [Zeng et al., 2612.13385](https://arxiv.org/abs/2612.13385), §§3-4, p. 6-8 **[PDF lu]** | La perte de validation baisse de 11 % (-0,072) sur trajectoires répétées ; les modèles 18 couches ou *upcyclés* non liés surapprennent (+0,106 et +0,020). |
| BabyLM 100 M mots (test de rareté contrôlé) | [Hotta et al., 2611.06206](https://arxiv.org/abs/2611.06206), tableau 1, p. 5 **[PDF lu]** | `12×4` bouclé = 76,16 ± 0,45 ; `48×1` non lié = 70,80 ± 0,60 ; **`12×1` non lié = 75,21 ± 0,68** (`p ≈ 0,12`). La baisse du nombre de paramètres explique l'essentiel de l'écart. |
| ViT-B/16 sur ImageNet | [Padmanaban, 2512.01059](https://arxiv.org/abs/2512.01059), tableau 2, p. 4 **[PDF lu]** | Retirer 32,7 % des paramètres soit par partage MLP (`81,47 %`) soit par réduction de largeur MLP (`81,25 %`) bat le ViT-B/16 complet (`81,05 %`). |
| Texte frais (116 préentraînements) | [Schwethelm et al., 2604.21106](https://arxiv.org/abs/2604.21106), §4-5 **[PDF lu]** | Une passe partagée vaut `φ = 0,46` bloc unique (chute à `0,38` avec BPTT tronquée). À calcul égal sur données fraîches, les poids distincts gagnent. |
| Parole réelle (100h vs 960h) | [Kaloga et al. / LARM, 2606.04678](https://arxiv.org/abs/2606.04678), tableau 1, p. 7 **[PDF lu]** | **Seul cas réel où la boucle bat nettement à la fois le contrôle court (26,78 -> 11,34 WER) et le contrôle profond non lié (14,43 -> 11,34 WER)** quand les données manquent. |

Conclusion opérationnelle : comparer uniquement `Boucle` et `Distinct` à profondeur égale ne prouve rien sur le partage de poids. Les contrôles **Court** (`r=1`, mêmes paramètres et même largeur) et **Étroit** (mêmes paramètres, canaux réduits) sont obligatoires.

### 2.4 Débats communautaires et critiques fin 2026

La revue des fils Hacker News (API Algolia), des tickets GitHub, des billets techniques et des synthèses de décembre 2026 converge vers quatre constats **[Vérifié en ligne]** :

1. **Un mécanisme de calcul, pas de mémoire factuelle.** Sebastian Raschka (9 septembre 2026), la synthèse de Haoyang Su (HF Blog, 18 décembre 2026) et [Ouro (`2510.25741`)](https://arxiv.org/abs/2510.25741) convergent : les boucles aident la composition multi-étapes et la croissance du champ récepteur, tandis que le rappel factuel suit le nombre de paramètres uniques.
2. **Des résultats négatifs quand on évalue proprement.** Empero AI ([Flowtivity](https://flowtivity.ai/blog/recurrent-looped-transformer-debunked/), sept.-oct. 2026) a reproduit le RLT inter-jetons (`2610.07591`) sur 500 M de jetons : à 140 M paramètres, le RLT perd face au Transformer classique (3,688 contre 3,642 nats, et 3,666 avec rétroaction mise à zéro) pour un entraînement 15× à 20× plus lent. De même, Jason Titus (Tiltastech, correction du 7 décembre 2026 après critique sur X et HN #50770858) a retiré son annonce initiale de +18,3 points sur Qwen4-35B-A3B : avec un protocole équitable sur 3 graines, la boucle donne **0 gain de précision globale** (82,6 % contre 82,0 %) mais divise par deux les jetons de réflexion sur les tâches de planification structurée.
3. **Coûts cachés en production et fragilité.** `ByteDance/Ouro` (GitHub renvoie 404) a perdu le support natif vLLM et tolère mal la quantification 4 bits selon `r/LocalLLaMA` **[Extrait]**. Dupliquer un cache K/V par itération multiplie la mémoire (corrigé par cache dernière passe dans Dory 2.0, 22 décembre 2026). Dans la même veine, les commentateurs de HN #51031390 relèvent que Dory 2.0 compare ses scores à des MoE parcimonieux (3-4 B actifs) plutôt qu'à des modèles denses.
4. **Démystification du « raisonnement caché ».** Le fil HN sur GPT-6 Astra (521 points, 162 commentaires, #49627370), [Clouded Judgement](https://cloudedjudgement.substack.com/p/clouded-judgement-9426-recurrent) (4 septembre 2026) et la réponse de Jakub Pachocki (`@merettm`, 2 septembre 2026, citée mot pour mot par Raschka et Clouded Judgement) relativisent la panique : la profondeur de calcul d'Astra reste à un facteur 2 près de GPT-4, et l'opacité des chaînes de pensée ne dépend pas spécifiquement des boucles.

---

## 3. Comparatif des 7 articles d'ancrage évalués

| Article (arXiv, date) | Domaine et type de données | Faisabilité RTX 3060 (6 Go) | Dépôt officiel | Lacune principale testable | Verdict |
|---|---|---|---|---|---|
| **[Looped ConvNeXt (`2612.37755`, déc. 2026)](https://arxiv.org/abs/2612.37755)** | Images naturelles, SSL, génération (**Réelles**) | **Élevée** (presets `Atto` 3,56 M / `Nano`, adaptés à 32-64 px) | [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext) (propre, actif) | Croisement boucle × quantité de données `N` avec contrôles `Étroit`/`Court`, et délier *seulement* les convs `7×7` (+0,19 M sur `LC-11.9`, p. 13) | **Recommandé (ancre principale)** |
| **[Training Crossroads (`2608.04879`, août 2026)](https://arxiv.org/abs/2608.04879)** | CIFAR-100 (**Réelles**) | **Très élevée** (`dim=256`, < 2 Go VRAM) | Aucun (100-150 lignes PyTorch) | Rareté `N`, `Loop-μP` `1/N`, réinjection d'entrée et supervision profonde face à l'effondrement en extrapolation | **Contre-proposition 1** |
| **[LAST (`2610.01926`, oct. 2026)](https://arxiv.org/abs/2610.01926)** / [LARM (`2606.04678`)](https://arxiv.org/abs/2606.04678) | Audio (ESC-50, FMA-Small, SpeechCommands, LibriSpeech) (**Réelles**) | **Élevée** sur petits jeux audio ou porté en vision | Aucun | Boucle `[CLS]` avec K/V figés face à boucle complète et non bouclé selon `N`, et extrapolation `R_test > R_train` (non testée, p. 4) | **Contre-proposition 2** |
| **[RD-ViT (`2605.03999`, mai 2026)](https://arxiv.org/abs/2605.03999)** | IRM cardiaque ACDC, ToothFairy2 (**Réelles**) | **Élevée** en 2D (2,6-4,2 M, tourné sur T4) | Absent (`zhiruizz/RD-ViT` = autre papier) | Multi-graines (`seed=42` seul), contrôles à paramètres égaux, MoE en 3D | Écarté : trop de mécanismes couplés, pas de dépôt |
| **[LoopSight (`2611.28575`, nov. 2026)](https://arxiv.org/abs/2611.28575)** / [LoopViT (`2602.02156`)](https://arxiv.org/abs/2602.02156) | ARC (**Synthétiques**), Visual Sudoku (**Hybride** MNIST + grille), ImageNet-100 (**Réelles**) | **Élevée** pour 4,0 M sur Sudoku visuel / petites images | [`feufhd/LoopSight`](https://github.com/feufhd/LoopSight), [`WenjieShu/LoopViT`](https://github.com/WenjieShu/LoopViT) | ImageNet-100 tableau 5 sans contrôle 36 couches ni 6 couches (`r=1`), ni balayage de `N` | Secondaire : cœur orienté puzzles ARC |
| **[Deep Thinking / DT-Recall (`2202.05826`, 2022)](https://arxiv.org/abs/2202.05826)** | Labyrinthes, préfixes (**Synthétiques**) + échecs Lichess (**Jeu réel**) | **Très élevée** (ResNet conv 1-5 M) | [`aks2203/deep-thinking`](https://github.com/aks2203/deep-thinking) (92 étoiles) | Transfert du *Recall* sur tâches perceptives réelles à graphe spatial | Écarté : trop éloigné de données réelles |
| **[TRM (`2510.04871`, 2025)](https://arxiv.org/abs/2510.04871)** / [FPRM (`2606.18206`, 2026)](https://arxiv.org/abs/2606.18206) | Sudoku-Extreme, Maze-Hard, ARC (**Synthétiques**) | **Faible à modérée** (L40S 36h pour TRM Sudoku) | `TinyRecursiveModels` (archivé) ; `olivkoch/nano-trm` (propre) | Transfert du double état `(y, z)` hors puzzles | Écarté : synthétique + `puzzle_embeddings` ~435 M |

---

## 4. Méthodologie détaillée de la proposition recommandée

### 4.1 Données réelles (choisir 1 jeu principal + 1 confirmation)

Tous les jeux comptent 9 ou 10 classes, ce qui permet une grille propre `N ∈ {500, 2 500, 10 000, tout}` (50 à 2 000+ images par classe).

| Jeu | Taille et accès | Atout et limite pour l'audit des données |
|---|---|---|
| **EuroSAT RGB** (recommandé en principal ou confirmation) | 27 000 images Sentinel-2 (64×64, 10 classes), 94,7 Mo, licence MIT ([Zenodo](https://zenodo.org/records/7711810)) | Données satellite réelles, taille idéale pour un petit ConvNeXt V2. **Limite à auditer** : des tuiles géographiquement voisines peuvent tomber dans le train et le test. |
| **PathMNIST** (alternative sans fuite spatiale) | MedMNIST v2, histopathologie côlon (9 classes), licence CC BY 4.0 | Séparation officielle par patient (aucune fuite entre tuiles voisines). Image 28×28 ou 64×64 (v2+). |
| **CIFAR-10** | 50 000 train / 10 000 test (32×32, 10 classes), 163 Mo | Référence universelle comparable à `2102.11011`, `1902.09701` et `2003.12843`. Licence explicite introuvable (ne pas redistribuer). |
| **CIFAR-100** (alternative plus difficile) | 50 000 train / 10 000 test (32×32, 100 classes) | Plafond plus bas qui limite la saturation à grand `N`, mais moins de 50 images/classe devient instable à `N=500`. |

Couples recommandés : **EuroSAT RGB + CIFAR-10**, ou **PathMNIST + CIFAR-10** pour éliminer tout risque de proximité spatiale dans l'évaluation.

### 4.2 Quatre architectures contrôlées (adaptées de `LouisCroix/looped-convnext`)

Partir d'un ConvNeXt V2 compact (`Atto` / `Nano`) en adaptant la couche d'entrée (`stem` pas 1 ou 2 pour 32×32 ou 64×64). Comme le montre le tableau 1 de `2612.37755` (p. 4), les paramètres se concentrent dans les étages profonds (l'étage 4 en compte ~60× plus que l'étage 1 à calcul égal). Garder les premiers étages légers identiques et agir sur l'étage 3 (ou les étages 3-4) reproduit fidèlement l'article :

| Bras | Construction (étage principal) | Paramètres | Calcul (FLOPs) | Rôle expérimental |
|---|---|---:|---:|---|
| **Distinct** | 4 blocs ConvNeXt V2 différents | Référence (`P`) | Référence (`F`) | Mesure le gain d'avoir des poids neufs |
| **Boucle** | 1 bloc ConvNeXt V2 répété 4 fois | ~`P / 2,5` à `P / 3,4` | `F` | Même profondeur déroulée et même calcul que Distinct |
| **Étroit** | 4 blocs différents, canaux réduits | = params de Boucle | < `F` | Isole partage de poids contre réduction de largeur (`2605.10661`, tableau 4) |
| **Court** | 1 bloc sans répétition, même largeur | = params de Boucle | < `F` | Isole ce qu'ajoutent les passes répétées (`2611.06206`) |

*Note de transparence.* Comme Étroit et Court consomment moins de FLOPs que Boucle, aucun bras ne peut égaliser simultanément profondeur, paramètres et calcul. Il faut l'écrire explicitement : les contrôles bornent l'interprétation au lieu de la fermer complètement.

### 4.3 Hypothèses préenregistrées (avant le premier run final)

On note `Δ(N) = précision(Boucle) - précision(Distinct)` en points de pourcentage (moyenne appariée sur les graines).

- **H1 (rareté / répétition).** `Δ(N=500) - Δ(N=complet) ≥ 2 points`. Confirmée si l'IC 95 % est entièrement ≥ 2, réfutée s'il est entièrement < 2, indécise sinon.
- **H2 (régime complet).** Au jeu complet, Distinct gagne (`Δ(complet) < 0`), en accord avec `2612.37755` (tableau 4, p. 7) et `2612.06303` (§4.1, p. 5).
- **H3 (partage contre petite taille).** À `N=500`, Boucle bat à la fois Étroit **et** Court (IC 95 % des écarts > 0). Si Boucle bat Distinct mais fait jeu égal avec Court ou Étroit, c'est un résultat négatif net qui étend Hotta et al. (`2611.06206`) aux images réelles.

### 4.4 Contrôles techniques obligatoires (issus de la littérature primaire)

1. **Séparation stricte.** Mettre 10 % de l'entraînement en validation pour le choix du taux d'apprentissage et les vérifications de pilote. Le test officiel ne sert qu'une fois à la fin.
2. **Même nombre de pas d'optimisation à chaque `N`** (comme [Bornschein et al., 2009.12583](https://arxiv.org/abs/2009.12583), p. 4). Sans cela, réduire `N` réduirait aussi le temps d'entraînement.
3. **Sous-ensembles imbriqués et graines appariées.** 5 graines par configuration. À graine égale, les quatre réseaux voient exactement les mêmes images (et le lot `500` est inclus dans `2 500`, puis `10 000`). Comparaison par intervalles de confiance appariés et test de McNemar par image.
4. **Taux d'apprentissage réglé par architecture.** Un bloc répété accumule `R` fois plus de gradients par pas (`2606.18524` ; `2609.19107`, p. 7). Réutiliser le LR de Distinct pénaliserait artificiellement Boucle.
5. **Vérification de `Loop-μP` (`1/R`) dans le pilote.** Les incréments d'un bloc répété sont positivement corrélés et croissent en `Θ(R)` et non en `Θ(√L)` ([2606.18524](https://arxiv.org/abs/2606.18524), §3.2, p. 5-6). Tester la branche résiduelle divisée par `R` contre l'échelle non modifiée dès le pilote.
6. **Normalisation adaptée aux boucles.** ConvNeXt V2 utilise LayerNorm + GRN (sans BatchNorm partagée), ce qui évite les biais de statistiques entre itérations documentés par [MDEQ (`2006.08656`)](https://arxiv.org/abs/2006.08656) et [Schwarzschild et al. (`2102.11011`)](https://arxiv.org/abs/2102.11011).
7. **Régularisation stable et EMA.** Désactiver ou échelonner le DropPath le long de la profondeur déroulée (`2612.37755`, annexe B, p. 17), garder une augmentation identique pour tous les bras, et utiliser l'EMA (`0,999`) pour éviter l'oscillation tardive à petit `N` ([TRM, `2510.04871`](https://arxiv.org/abs/2510.04871), tableau 1, p. 5).
8. **Limite sur la largeur.** Un petit modèle sur 6 Go VRAM reste étroit, ce qui désavantage potentiellement la boucle (`2605.10661`, tableau 1, p. 4). Ne pas généraliser les conclusions aux grands réseaux.

### 4.5 Une extension ciblée optionnelle (en choisir une seule après le cœur)

- **Option A (conjecture ouverte des auteurs, `2612.37755`, p. 13).** Délier **uniquement** les filtres spatiaux en profondeur (`7×7` depthwise) entre passes tout en gardant les MLP `1×1` partagés (+1 à 2 % de paramètres, 0 FLOP supplémentaire ; +0,19 M sur `LC-11.9`).
- **Option B (`Loop-μP` en vision).** Comparer systématiquement la mise à l'échelle résiduelle `1/R` contre sans échelle sur une grille de taux d'apprentissage dans ConvNeXt V2.
- **Option C (`ConvNeXt` vs `ViT-5` en faible donnée).** Utiliser le `Looped ViT-5` déjà présent dans `LouisCroix/looped-convnext` à `N=500` et `N=complet` pour vérifier si le biais inductif convolutionnel s'accroît quand les données diminuent.

### 4.6 Diagnostics mécanistes sans réentraînement (au-delà du Top-1)

Directement repris de [Ivars Grimalt (`2612.06303`)](https://arxiv.org/abs/2612.06303) et [bViT (`2605.10661`)](https://arxiv.org/abs/2605.10661), peu coûteux en calcul :

1. **Sortie précoce à tête figée.** Appliquer la norme finale et la tête linéaires figées après chaque passe `t = 1..R` pour tracer la courbe de précision par itération (`2612.06303`, fig. 5-6, p. 8).
2. **Géométrie des incréments.** Mesurer le cosinus consécutif `cos(Δx_t, Δx_{t+1})`, la rectitude `||x_T - x_0|| / L` et la norme du résidu `||x_{t+1} - x_t||` (`2612.06303`, tableau 3, p. 7 ; `2606.18524`, fig. 5, p. 8).
3. **Extrapolation et raffinement d'Euler.** Évaluer le modèle entraîné avec `R_test > R_train` à pas `Δt = 1` (effondrement éventuel) puis à horizon fixe avec pas `Δt = 1/R` (`2612.06303`, tableau 1, p. 4).
4. **Écart train/test, calibration et erreurs appariées.** Courbe de surapprentissage, erreur de calibration (ECE / NLL calibrée par température comme `2009.12583`, §3.1), et inspection visuelle des images où Boucle et Distinct divergent de façon reproductible sur plusieurs graines.

### 4.7 Pilote, budget de calcul et répartition à trois

**Pilote Go/No-Go (12 entraînements, ~1 à 2,5 h estimées sur RTX 3060 6 Go [Inférence]).** `Distinct`, `Boucle` et `Étroit` × `{500, tout}` × 2 graines réservées (validation uniquement).
- Durée par run `Distinct`/`Boucle` ≤ 15 min (15-25 min : garder 1 jeu seul ; > 25 min : réduire la largeur de tous les bras ou revenir au plan B).
- Mémoire VRAM ≤ 5 Go.
- `Boucle` atteint ≥ 99 % en entraînement sur 500 images (sinon 1 seul ajustement LR / `Loop-μP`).
- `Distinct` crédible sur tout le jeu (pas effondré, pas saturé à 99,9 %).
- **Le signe de `Δ` n'est pas un critère d'arrêt.**

**Budget complet estimé [Inférence].** 24 runs de réglage + 80 runs cœur (4 bras × 4 tailles × 5 graines) + ~20 runs pour une extension optionnelle = **~124 entraînements courts**, soit **10 à 18 h** sur RTX 3060 6 Go (un second jeu de données ajoute 27 à 45 runs).

**Répartition suggérée à trois (pour que chacun maîtrise tout à l'oral).**
- *Membre 1 :* données, audit des fuites (tuiles EuroSAT / doublons), sous-ensembles imbriqués et pipeline d'évaluation / calibration.
- *Membre 2 :* adaptation de `LouisCroix/looped-convnext` (4 bras, vérifications FLOPs/paramètres, `Loop-μP`, réglage LR).
- *Membre 3 :* diagnostics mécanistes (sortie précoce, cosinus/rectitude, raffinement d'Euler), tests statistiques (IC appariés, McNemar) et figures d'erreurs.
- Les trois relisent le protocole avant le pilote et s'échangent une revue croisée des résultats.

---

## 5. Sources, dépôts et limites d'accès

### 5.1 Articles primaires cités (`export.arxiv.org` et PDF lus)

- **Vision récente (2025-2026) :** [Looped ConvNeXt `2612.37755`](https://arxiv.org/abs/2612.37755) **[PDF lu]**, [Ivars Grimalt `2612.06303`](https://arxiv.org/abs/2612.06303) **[PDF lu]**, [bViT `2605.10661`](https://arxiv.org/abs/2605.10661) **[PDF lu]**, [Training Crossroads `2608.04879`](https://arxiv.org/abs/2608.04879) **[PDF lu]**, [reViT `2610.12448`](https://arxiv.org/abs/2610.12448) **[PDF lu]**, [Raptor `2512.19941`](https://arxiv.org/abs/2512.19941) **[PDF lu]**, [Padmanaban `2512.01059`](https://arxiv.org/abs/2512.01059) **[PDF lu]**, [LoopSight `2611.28575`](https://arxiv.org/abs/2611.28575) **[PDF lu]**, [LoopViT `2602.02156`](https://arxiv.org/abs/2602.02156) **[PDF lu]**, [RD-ViT `2605.03999`](https://arxiv.org/abs/2605.03999) **[PDF lu]**, [ReSEViT `2610.24602` (non bouclé)](https://arxiv.org/abs/2610.24602) **[PDF lu]**, [ELT `2604.09168`](https://arxiv.org/abs/2604.09168) **[Résumé seul]**.
- **Audio et parole (2026) :** [LAST `2610.01926`](https://arxiv.org/abs/2610.01926) **[PDF lu]**, [LARM `2606.04678`](https://arxiv.org/abs/2606.04678) **[PDF lu]**.
- **Rareté des données, lois d'échelle et optimisation (2026) :** [Loop-μP `2606.18524`](https://arxiv.org/abs/2606.18524) **[PDF lu]**, [Chen et al. `2609.19107`](https://arxiv.org/abs/2609.19107) **[PDF lu]**, [Hotta et al. `2611.06206`](https://arxiv.org/abs/2611.06206) **[PDF lu]**, [Zeng et al. / MiMiMo `2612.13385`](https://arxiv.org/abs/2612.13385) **[PDF lu]**, [Schwethelm et al. `2604.21106`](https://arxiv.org/abs/2604.21106) **[PDF lu]**, [Parcae `2604.12946`](https://arxiv.org/abs/2604.12946) **[PDF lu]**, [FPRM `2606.18206`](https://arxiv.org/abs/2606.18206) **[PDF lu]**, [Minh Le et al. survey `2611.35712`](https://arxiv.org/abs/2611.35712) **[PDF lu]**.
- **LLM bouclés et puzzles récursifs :** [Huginn `2502.05171`](https://arxiv.org/abs/2502.05171) **[PDF lu]**, [Ouro `2510.25741`](https://arxiv.org/abs/2510.25741) **[PDF lu]**, [HRM `2506.21734`](https://arxiv.org/abs/2506.21734) **[PDF lu]**, [TRM `2510.04871`](https://arxiv.org/abs/2510.04871) **[PDF lu]**, [RLT `2610.07591`](https://arxiv.org/abs/2610.07591) **[Vérifié en ligne]**, [Roye-Azar et al. `2512.11847`](https://arxiv.org/abs/2512.11847) **[Extrait]**.
- **Fondations et méthodologie :** [Eigen et al. `1312.1847`](https://arxiv.org/abs/1312.1847) **[PDF lu]**, [Universal Transformer `1807.03819`](https://arxiv.org/abs/1807.03819) **[Résumé seul]**, [LruNet `1901.09615`](https://arxiv.org/abs/1901.09615) **[PDF lu]**, [Savarese & Maire `1902.09701`](https://arxiv.org/abs/1902.09701) **[PDF lu]**, [DEQ `1909.01377`](https://arxiv.org/abs/1909.01377) **[PDF lu]**, [MDEQ `2006.08656`](https://arxiv.org/abs/2006.08656) **[PDF lu]**, [Brigato & Iocchi `2003.12843`](https://arxiv.org/abs/2003.12843) **[PDF lu]**, [Bornschein et al. `2009.12583`](https://arxiv.org/abs/2009.12583) **[PDF lu]**, [RepeatNet `2101.05650`](https://arxiv.org/abs/2101.05650) **[PDF lu]**, [Schwarzschild et al. `2102.11011`](https://arxiv.org/abs/2102.11011) **[PDF lu]**, [Bansal et al. / DT-Recall `2202.05826`](https://arxiv.org/abs/2202.05826) **[PDF lu]**.

### 5.2 Dépôts GitHub et Hugging Face vérifiés

- [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext) (`2612.37755`, actif au 30 déc. 2026) **[Vérifié en ligne]**
- [`jaume2000/dynamics_skip_nn`](https://github.com/jaume2000/dynamics_skip_nn) (`2612.06303`) **[Vérifié en ligne]**
- [`qlabs-eng/scaling-exponents`](https://github.com/qlabs-eng/scaling-exponents) (`2609.19107`) **[Vérifié en ligne]**
- [`ngocdaobao/Awesome-Looped-Transformers`](https://github.com/ngocdaobao/Awesome-Looped-Transformers) (liste d'articles compagnon de `2611.35712`, 140 étoiles) **[Vérifié en ligne]**
- [`Hoyant-Su/Looped-Transformers`](https://github.com/Hoyant-Su/Looped-Transformers) (catalogue vivant séparé de Haoyang Su, 671 articles, 168 dépôts, 77 checkpoints HF) **[Vérifié en ligne]**
- [`feufhd/LoopSight`](https://github.com/feufhd/LoopSight) et [`WenjieShu/LoopViT`](https://github.com/WenjieShu/LoopViT) **[Vérifié en ligne]**
- [`aks2203/deep-thinking`](https://github.com/aks2203/deep-thinking) **[Vérifié en ligne]**
- [`olivkoch/nano-trm`](https://github.com/olivkoch/nano-trm) et [`krychu/hrm`](https://github.com/krychu/hrm) (alternatives propres à `TinyRecursiveModels` / `sapientinc/HRM`) **[Vérifié en ligne]**
- [`seal-rg/recurrent-pretraining`](https://github.com/seal-rg/recurrent-pretraining) (note : l'URL sans tiret citée dans le PDF `2502.05171` renvoie 404) **[Vérifié en ligne]**

### 5.3 Communauté, blogs et discussions vérifiées

- Sebastian Raschka, [*GPT-6 Astra, Looped Transformers, and Hidden Reasoning*](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) (9 sept. 2026) et bulletin du 19 déc. 2026 **[Vérifié en ligne]**.
- Flowtivity / Empero AI, [*Recurrent Looped Transformer: What Survives After the Hype*](https://flowtivity.ai/blog/recurrent-looped-transformer-debunked/) (sept.-oct. 2026) **[Vérifié en ligne]**.
- Jason Titus / Tiltastech, correction du 7 déc. 2026 sur Qwen4-35B-A3B bouclé (HN [#50770858](https://news.ycombinator.com/item?id=50770858)) **[Vérifié en ligne]**.
- ARC Prize Foundation, *The Hidden Drivers of HRM's Performance on ARC-AGI* (15 août 2025) **[Vérifié en ligne]**.
- Haoyang Su (HF Blog), *Why Looped Transformer Papers Seem to Contradict Each Other* (18 déc. 2026) **[Vérifié en ligne]**.
- Clouded Judgement (4 sept. 2026) et citation directe de Jakub Pachocki (`@merettm`, 2 sept. 2026) **[Vérifié en ligne]**.
- Fils Hacker News via API Algolia : [#49627370](https://news.ycombinator.com/item?id=49627370) (521 pts), [#44699452](https://news.ycombinator.com/item?id=44699452) (339 pts), [#45506268](https://news.ycombinator.com/item?id=45506268) (323 pts), [#47431671](https://news.ycombinator.com/item?id=47431671) (265 pts), [#43004416](https://news.ycombinator.com/item?id=43004416) (149 pts), [#51031390](https://news.ycombinator.com/item?id=51031390) (98 pts) **[Vérifié en ligne]**.

### 5.4 Limites d'accès et points non vérifiés

- **alphaXiv (`alphaxiv.org`).** Les requêtes HTTP directes ont renvoyé `HTTP 403` ; seuls les résumés indexés en recherche ont été vus (**pas** les compteurs de votes ni les fils de commentaires en direct).
- **Reddit.** `reddit.com/*.json` a renvoyé `HTTP 403` ; les retours sur Ouro, Dory 2.0 et TRM proviennent d'extraits de recherche **[Extrait]**.
- **X / Twitter.** Accès direct bloqué par écran JavaScript ; les messages clés n'ont été vérifiés que lorsqu'ils étaient cités intégralement dans des blogs primaires ou reliés sur Hacker News.
- **Interconnects.** Page Substack partiellement payante ; couverture limitée à des extraits **[Extrait]**.
- **Non mesuré à ce stade.** Temps d'entraînement et VRAM réels sur notre RTX 3060, amplitude réelle de `Δ(N)` sur EuroSAT/PathMNIST/CIFAR-10, et licence explicite de CIFAR-10.
- **Statut éditorial.** La majorité des articles de 2026 cités sont des prépublications récentes non nécessairement relues par des pairs.
