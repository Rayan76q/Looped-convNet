# Quel sujet de mini-recherche en ML choisir fin 2026 ?

*Recherche du 28 décembre 2026. Aucun entraînement n'a été lancé ; toutes les durées sont des estimations.*

**Comment lire ce document.** Chaque fait renvoie à sa source. **[Inférence]** signale notre propre raisonnement, **[Résumé seul]** un article dont nous n'avons lu que le résumé, **[Extrait]** une page vue seulement dans un résultat de recherche. Les pages citées sont celles du PDF.

---

## 1. Verdict

**Recommandation : les réseaux en boucle face au manque de données.** Un réseau « en boucle » applique plusieurs fois les mêmes couches au lieu d'en empiler de nouvelles. La question :

> **Quand on a peu d'images, vaut-il mieux répéter les mêmes couches ou en ajouter de nouvelles ?**

**Ce sujet bat le sujet actuel** ([« apprendre d'une IA qui se trompe »](/home/rayan768/Projects/ML/research/apprendre-dune-ia-pertinence.md)). Il fait au moins aussi bien sur chaque critère, donc le résultat ne dépend pas de la pondération. L'écart vient surtout de l'actualité et de la clarté : une seule phrase à expliquer, et un résultat récent sur le texte à tester sur des images.

**Deuxième choix : le sujet actuel.** Il reste bon et son protocole est déjà écrit. Si la date de rendu est très proche, le garder est raisonnable.

**Première étape :** un pilote de 12 entraînements, avec des seuils déjà fixés (section 5).

**La réserve principale :** un effet proche est déjà montré sur du *texte*, et il pourrait venir surtout du nombre de paramètres, pas de la répétition elle-même (section 2, A). Le projet teste s'il se retrouve sur des *images*. C'est une vérification utile, pas une découverte.

### Grille de notation (sur 5, notre jugement)

| Critère | **A. Boucle × données** | Sujet actuel | B. Tableaux mal étiquetés | C. Confiance et texte abîmé | D. Représentations figées |
|---|---|---|---|---|---|
| Rigueur, accord avec le cours | **5** | 5 | 4 | 3 | 4 |
| Faisable sur notre machine | **4** | 4 | 5 | 4 | 5 |
| Originalité | **3** | 2 | 3 | 1 | 1 |
| Actualité | **5** | 4 | 4 | 4 | 3 |
| Valeur sur un CV | **4** | 3 | 3 | 3 | 2 |
| Explicable par les trois | **5** | 4 | 3 | 3 | 5 |
| **Total sur 30** | **26** | **22** | **22** | **18** | **20** |

**Pourquoi ces notes**

- **A.** Un seul facteur change à la fois et le thème « complexité du modèle et quantité de données » est dans la liste de l'enseignant. Une centaine d'entraînements courts : faisable, à confirmer par le pilote. Originalité moyenne, car le texte a déjà sa réponse. Le groupe entraîne lui-même ses réseaux, ce qui compte sur un CV.
- **Sujet actuel.** Protocole très solide. Originalité limitée, car [Burns et al.](https://arxiv.org/abs/2312.09390) ont déjà comparé erreurs imitables et erreurs au hasard. La distillation (un petit modèle apprend d'un grand) reste actuelle. La note CV monte à 4 avec un dépôt reproductible, mais c'est vrai aussi pour les autres sujets.
- **B.** Très peu de calcul. Mais le modèle central, TabPFN, est difficile à expliquer en détail, et le groupe n'entraînerait aucun réseau. À égalité avec le sujet actuel ; nous plaçons ce dernier devant parce qu'il est déjà préparé.
- **C.** Sujet neuf, mais déjà encombré : une étude très proche existe.
- **D.** Le plus simple et le plus sûr, mais le résultat est attendu et le format très courant.

---

## 2. Liste courte

### A. Réseaux en boucle et quantité de données — recommandé

**Question exacte.** À profondeur et calcul égaux, l'écart de précision entre un réseau qui répète ses blocs et un réseau aux blocs tous différents dépend-il du nombre d'images d'entraînement ?

**L'idée.** Un *paramètre* est un nombre réglé pendant l'entraînement. Répéter un bloc quatre fois donne la même quantité de calcul que quatre blocs différents, avec environ 3,4 fois moins de paramètres. Avec peu d'exemples, moins de paramètres pourrait limiter l'apprentissage par cœur. Avec beaucoup d'exemples, cela pourrait devenir un handicap.

**Deux repères, qui ne se contredisent pas vraiment**

| Prédiction | Source | Ce qui est montré |
|---|---|---|
| Le classement **ne change pas** avec la quantité de données | [Bornschein et al., 2020](https://arxiv.org/abs/2009.12583), p. 6 | Aucune paire d'architectures dont les courbes se croisent au-delà des marges d'incertitude, pour des réseaux assez grands |
| Le classement **change** | [Brigato et Iocchi, 2020](https://arxiv.org/abs/2003.12843), tableau II, p. 5 | CIFAR-10 sans augmentation : un petit réseau bat ResNet-20 avec 10 images par classe (0,297 contre 0,233) et perd avec 1 280 (0,623 contre 0,715) |

La seconde étude garde la meilleure précision observée *sur le test* (p. 3), ce qui gonfle les scores. Aucune des deux n'isole la répétition des couches.

**Attention à l'oral :** ne présentez pas ces études comme une contradiction. Bornschein et al. ne parlent que de réseaux « assez grands », c'est-à-dire dont le doublement n'améliore plus le résultat (p. 6). Le petit réseau de Brigato et Iocchi n'a que 27 000 paramètres (tableau I, p. 3) et profite d'un dropout de 0,7 que ResNet-20 n'a pas. Nos réseaux ne rempliront sans doute pas la condition de Bornschein et al. : notre expérience ne pourra donc ni confirmer ni réfuter leur hypothèse. **[Inférence]**

**Hypothèses, à figer avant les essais.** On note Δ = précision(Boucle) − précision(Distinct), en points.

- **H1.** Δ est plus grand avec 500 images qu'avec 45 000, d'au moins 2 points. *Réfutée* si l'intervalle de confiance à 95 % de cette différence est entièrement sous 2 points ; *indécise* s'il contient 2.
- **H2.** Avec toutes les données, Distinct gagne (Δ < 0). C'est ce qu'annoncent les travaux sur images cités ci-dessous.
- **H3.** Avec 500 images, Boucle bat aussi Étroit **et** Court, qui ont autant de paramètres sans rien répéter. Sinon, rien n'indique que la répétition apporte plus qu'une simple réduction du nombre de paramètres. Battre Étroit seul ne suffit pas : bViT montre déjà cet avantage avec toutes les données.

**Travaux les plus proches**

*Sur le texte, l'effet est déjà documenté.*

- [Chen et al., sept. 2026](https://arxiv.org/abs/2609.19107) (§5, p. 11-12) : quand les données sont limitées et relues, la boucle a un effet régularisant utile ; avec des données fraîches, une ou deux répétitions suffisent (annexe D.1, p. 41).
- [Hotta et al., nov. 2026](https://arxiv.org/abs/2611.06206) (tableau 1, p. 5) : sur 100 millions de mots, 12 couches répétées 4 fois battent 48 couches distinctes (76,16 contre 70,80 sur un test de grammaire), avec trois graines. **Mais 12 couches sans répétition font déjà 75,21** : l'écart avec la boucle n'est pas significatif (p ≈ 0,12). Avec peu de données, le gain vient donc peut-être surtout du plus petit nombre de paramètres. C'est exactement ce que testent nos contrôles Étroit et Court.
- [Étude de décembre 2026](https://arxiv.org/abs/2612.13385) (p. 6-8) : c'est le partage des couches qui régularise, pas la profondeur.

*Sur les images, avec toutes les données, les blocs distincts gagnent le plus souvent.*

- [Looped ConvNeXt, 22 déc. 2026](https://arxiv.org/abs/2612.37755) (tableau 4, p. 7) : sur ImageNet, à profondeur et calcul égaux, davantage de blocs distincts apporte 1,06 à 2,77 points.
- [LruNet, 2019](https://arxiv.org/abs/1901.09615) (tableau 4, p. 3) : sur CIFAR-10, 88,45 % en boucle contre 90,27 % avec des couches nouvelles à même profondeur.
- [Eigen et al., 2013](https://arxiv.org/abs/1312.1847) (fig. 6-7, p. 7-8) : l'ancêtre direct. Non partagé meilleur à largeur et profondeur égales ; à peu près égal à nombre de paramètres égal.
- [Savarese et Maire, 2019](https://arxiv.org/abs/1902.09701) (tableau 1, p. 6) : contre-exemple, un partage fort fait presque jeu égal (4,01 % d'erreur contre 4,0 %).
- [Transformers d'images récurrents, août 2026](https://arxiv.org/abs/2608.04879) (p. 2-4) : sur CIFAR-100, le modèle classique gagne à calcul égal, le récurrent à paramètres égaux.
- [bViT, mai 2026](https://arxiv.org/abs/2605.10661) : sur ImageNet, un bloc unique répété 12 fois perd 1 point s'il est large (77,9 contre 78,9 %) mais 10 points s'il est étroit (68,1 contre 78,2 %) (tableau 1, p. 4). À paramètres égaux, le réseau large en boucle bat le réseau étroit sans boucle (77,9 contre 74,7 %, tableau 4, p. 14).
- [Ivars Grimalt, déc. 2026](https://arxiv.org/abs/2612.06303) (p. 5) : sur ImageNet, un seul bloc par étage dans un ConvNeXt perd 2,77 points (un seul essai).

**Ce qui reste ouvert.** Nous n'avons pas trouvé d'étude qui croise répétition des couches et nombre d'images, à profondeur et calcul égaux, avec un contrôle à paramètres égaux. La [synthèse de nov. 2026](https://arxiv.org/abs/2611.35712) (p. 10) classe parmi les questions ouvertes les conditions dans lesquelles une architecture en boucle est préférable.

**Données**

| Jeu | Taille | Accès et licence |
|---|---|---|
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (principal) | 60 000 images 32×32, 10 classes, 163 Mo | Téléchargement direct ; aucune licence explicite trouvée. Le citer, ne pas le redistribuer |
| [EuroSAT RGB](https://zenodo.org/records/7711810) (confirmation) | 27 000 images satellite, 10 classes, 94,7 Mo | Téléchargement direct, licence MIT. À réduire en 32×32 |

**Modèles.** Quatre petits réseaux à convolutions, à trois étages, entraînés de zéro. Comptes calculés à la main, hors normalisation :

| Réseau | Construction | Paramètres | Calcul par image | Rôle |
|---|---|---:|---:|---|
| **Distinct** | 4 blocs différents par étage | 1,64 M | 237 M opérations | Référence |
| **Boucle** | 1 bloc répété 4 fois par étage | 0,48 M | 237 M | Même profondeur, même calcul |
| **Étroit** | 4 blocs différents, moins de canaux | 0,46 M | 67 M | Autant de paramètres que Boucle |
| **Court** | 1 bloc par étage, sans répétition | 0,48 M | 67 M | Ce que la répétition ajoute |

Ils devraient tenir largement dans 6 Go. **[Inférence]**

**Plan minimal**

| Étape | Contenu | Entraînements |
|---|---|---:|
| Réglage CIFAR-10 | 4 réseaux × 3 vitesses d'apprentissage × 2 tailles, graine réservée | 24 |
| **Cœur, CIFAR-10** | 4 réseaux × 4 tailles (500, 2 500, 10 000, 45 000) × 5 graines | **80** |
| Réglage EuroSAT | 3 réseaux × 3 vitesses × 2 tailles | 18 |
| Confirmation EuroSAT | Distinct, Boucle, Étroit × 3 tailles × 3 graines | 27 |
| **Total** | | **149** |

Pour 10 000 pas de 128 images, nous estimons 8 à 15 minutes par entraînement pour Distinct et Boucle, 2 à 4 pour les deux autres. Soit **13 à 25 heures de calcul** au total. **[Inférence]** Le cœur seul (réglage compris) suffit pour un rapport complet : 9 à 17 heures.

**Contrôles et pièges**

- **Séparation.** 5 000 images de validation prises dans l'entraînement de CIFAR-10, seulement pour régler. Le test officiel sert une fois, à la fin, sur le dernier état du modèle.
- **Même nombre de pas à toutes les tailles**, comme Bornschein et al. (p. 4). Sinon, « moins d'images » voudrait aussi dire « moins d'entraînement ».
- **Mêmes images pour tous.** À graine égale, les réseaux voient le même sous-ensemble, et les petits ensembles sont inclus dans les grands. On compare donc par paires.
- **Vitesse d'apprentissage réglée par réseau.** Un bloc répété reçoit plusieurs corrections à chaque pas.
- **Échelle des blocs répétés.** [Loop-μP](https://arxiv.org/abs/2606.18524) (p. 1-2) montre, sur du texte, que les ajouts d'un bloc répété N fois s'additionnent dans la même direction et qu'il faut les diviser par N. Sans cela, Boucle pourrait perdre pour une raison d'optimisation. Choisir la règle avant les essais et la vérifier dans le pilote.
- **Largeur.** Nos réseaux sont étroits, ce qui peut désavantager Boucle (voir bViT). Ne pas généraliser aux grands réseaux.
- **Normalisation.** La normalisation habituelle par lot pose problème dans une boucle : [Schwarzschild et al.](https://arxiv.org/abs/2102.11011) (§3.1) en utilisent une par répétition. Prendre une normalisation par groupes, identique partout.
- **Limite impossible à supprimer.** Étroit a autant de paramètres que Boucle, mais 3,5 fois moins de calcul. On ne peut pas égaliser à la fois profondeur, paramètres et calcul : H3 donne un indice, pas une preuve.
- **Augmentation fixe** (retournement, recadrage). Chez Brigato et Iocchi, elle déplace le point de croisement.

**Analyse d'erreurs.** Regarder les images que Boucle réussit et que Distinct rate, et l'inverse ; la confusion par classe ; l'écart entre précision d'entraînement et de test ; la confiance sur les erreurs. Ne commenter que les différences qui se répètent sur plusieurs graines.

**Risque principal.** L'effet est plus petit que la variation entre graines. *Repli :* concentrer les essais sur 500 et 45 000 images avec plus de graines. Un écart constant reste un résultat : l'avantage ne dépendrait pas de la quantité de données dans la plage testée.

**Ce qu'un recruteur y verrait. [Inférence]** Des réseaux écrits et entraînés par le groupe, une comparaison équitable et un sujet dont on parle. L'annonce de stage de [Zenithon](https://zenithon.ai/careers/machine-learning-intern) (Paris/Montréal, été 2027) demande justement d'avoir entraîné soi-même des modèles et mené un projet « de la question au résultat écrit ».

**Ligne de CV.** *« Étude expérimentale du partage de couches dans des réseaux de neurones selon la quantité de données : [N] entraînements, 2 jeux d'images, 4 architectures contrôlées ; écart Boucle − Distinct de [x] points à 500 images et [y] à 45 000 (IC 95 % : [..]). Code reproductible : [lien]. »*

---

### B. Tableaux de données mal étiquetés

**Question exacte.** À taux d'erreur égal, des étiquettes fausses dégradent-elles davantage TabPFN ou des arbres de décision boostés, et cela change-t-il quand les erreurs touchent surtout les cas difficiles ?

**L'idée.** [TabPFN](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) est un modèle préentraîné pour les tableaux : il lit les exemples étiquetés comme un contexte, sans se réentraîner. Les arbres boostés, eux, s'entraînent sur ces étiquettes.

**Hypothèses.** (1) À 30 % d'erreurs au hasard, TabPFN perd moins d'AUC que les arbres, d'au moins 0,01 (l'AUC mesure la capacité à bien classer les cas entre eux ; 0,5 = hasard). (2) À taux égal, des erreurs concentrées sur les cas difficiles nuisent plus que des erreurs au hasard, pour les deux modèles.

**Travaux proches**

- [2604.04868](https://arxiv.org/abs/2604.04868) (fig. 10 ; tableau 7, p. 23) : jusqu'à 35 % d'étiquettes inversées, sans baisse d'AUC, mais sur données synthétiques et sans comparaison aux arbres. Les auteurs réclament des données réelles (p. 16).
- [2611.29627](https://arxiv.org/abs/2611.29627) (tableau 3, p. 13) : erreurs dans un seul sens, sur des données de cybersécurité ; les arbres y sont entraînés sur des étiquettes propres (p. 8), donc la comparaison n'est pas équitable.
- [2409.08647](https://arxiv.org/abs/2409.08647) (p. 18-19) : arbres boostés seuls, bruit simple, un seul essai par expérience.

**Reste ouvert.** Nous n'avons pas trouvé de comparaison équitable des deux sur tableaux réels avec des erreurs liées aux données. Plusieurs articles proches n'ont pas été ouverts (section 5).

**Données.** [Adult](https://archive.ics.uci.edu/dataset/2/adult) (48 842 lignes, 14 variables) et [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (45 211 lignes, 16 variables) : moins de 1 Mo chacun, CC BY 4.0.

**Modèles.** TabPFN v2 (13 à 29 Mo ; licence Apache 2.0 avec attribution ; la fiche conseille au moins 16 Go de mémoire vive, soit toute la nôtre), arbres boostés, régression logistique. Travailler avec environ 2 000 lignes d'exemples pour rester à l'aise. **[Inférence]**

**Plan minimal.** 3 modèles × 2 jeux × 7 conditions (propre ; 10, 20, 30 % × 2 types d'erreurs) × 5 graines = **210 ajustements**, probablement quelques heures au plus. **[Inférence]**

**Contrôles et pièges.** Même nombre d'erreurs par classe entre les deux types ; validation et test propres ; mêmes lignes pour tous ; « cas difficile » défini par un modèle entraîné sur un lot séparé. Adult est ancien : TabPFN a pu être mis au point en le regardant.

**Risque et repli.** Tous les modèles restent stables. *Repli :* monter à 40 % ou réduire à 200 exemples.

**Ce qu'un recruteur y verrait. [Inférence]** Une bonne maîtrise des données tabulaires, courantes en entreprise ; peu d'apprentissage profond « maison ».

**Ligne de CV.** *« Comparaison de la robustesse de TabPFN et d'arbres boostés à des étiquettes erronées sur 2 jeux réels : [N] ajustements, perte d'AUC de [x] contre [y] à 30 % d'erreurs. »*

---

### C. La confiance d'un modèle de décision quand le texte est abîmé

**Question exacte.** Quand on ajoute des fautes de frappe, la confiance d'un petit modèle de décision baisse-t-elle autant que sa précision, et de la même façon en français et en anglais ?

**L'idée.** Un *modèle de décision typé* renvoie une probabilité pour chaque réponse d'une liste, sans écrire de texte. La vague est partie de Jev, sorti le [15 septembre 2026](https://arxiv.org/abs/2609.32160) **[Résumé seul]**.

**Hypothèses.** (1) À 20 % de caractères abîmés, la précision baisse plus que la confiance moyenne. (2) Cet excès de confiance augmente davantage en français.

**Travail qui bloque la piste.** [2611.12521](https://arxiv.org/abs/2611.12521) (tableaux 20-21, p. 35) teste déjà 7 modèles ouverts avec 5, 10 et 20 % de fautes, et mesure la confiance. Seule la partie française resterait à explorer : les auteurs signalent que leurs données sont petites et en anglais.

**Données.** [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) (requêtes d'assistant vocal en de nombreuses langues, CC BY 4.0) ou [Banking77](https://huggingface.co/datasets/mteb/banking77) (9 993 + 3 076 phrases, anglais, MIT).

**Modèles.** Laya typed-decisions (421 M de paramètres, 842 Mo, Apache 2.0), qui devrait tenir dans 6 Go **[Inférence]** ; référence simple par comptage de mots. Son niveau en français n'a pas été vérifié.

**Plan minimal.** 2 modèles × 2 langues × 4 niveaux × 3 tirages de fautes = **48 évaluations**, sans gros entraînement.

**Contrôles et pièges.** Mêmes phrases dans les deux langues ; même taux de fautes ; comparer la baisse à celle de la référence. Une phrase trop abîmée peut n'avoir plus de bonne réponse.

**Risque et repli.** Le modèle est trop faible en français. *Repli :* anglais seul, mais l'originalité disparaît.

**Ce qu'un recruteur y verrait. [Inférence]** Un sujet d'évaluation actuel, mais proche de « j'ai testé un modèle ».

**Ligne de CV.** *« Évaluation de la fiabilité d'un modèle de décision sur texte bruité en français et en anglais : [N] conditions, erreur de calibration passant de [x] à [y]. »*

---

### D. Représentations préentraînées, peu d'étiquettes, nos propres photos

**Question exacte.** L'avantage d'une représentation préentraînée sur un petit réseau entraîné de zéro se réduit-il quand on passe à des photos prises par le groupe ?

**Hypothèses.** (1) L'avantage dépasse 20 points avec 5 images par classe et se réduit avec 500. (2) Sur nos photos, la représentation préentraînée perd moins de points que le petit réseau.

**Travaux proches.** Le terrain est très occupé : [comparaison réseau maison / préentraîné](https://arxiv.org/abs/2601.02246) sur 5 jeux **[Résumé seul]** ; [une seule étiquette par classe avec DINOv3](https://arxiv.org/abs/2612.30763) **[Résumé seul]**. Le plus instructif est [2611.25902](https://arxiv.org/abs/2611.25902) **[Résumé seul]** : un écart net entre deux modèles devient non concluant quand on supprime les recouvrements entre entraînement et test. Resterait surtout l'effet sur des photos locales.

**Données.** CIFAR-10 pour l'entraînement ; environ 200 photos du groupe, sans personnes identifiables, dans les mêmes classes.

**Modèles.** [DINOv2-small](https://huggingface.co/facebook/dinov2-small) figé (22 M de paramètres, 88 Mo, Apache 2.0) avec un classifieur linéaire ; petit réseau de zéro. Devrait tenir largement dans 6 Go. **[Inférence]**

**Plan minimal.** 2 modèles × 4 tailles × 5 graines = **40 entraînements**, évalués sur test d'origine, test dégradé et photos.

**Contrôles et pièges.** Mêmes images et même réduction de taille ; photos étiquetées avant de voir les prédictions. Le préentraînement a pu contenir des images proches du test, et 200 photos donnent des marges larges.

**Risque et repli.** Résultat évident dès le départ. *Repli :* étudier uniquement quelles photos échouent et pourquoi.

**Ce qu'un recruteur y verrait. [Inférence]** Un travail propre, mais difficile à distinguer d'un exercice de cours.

**Ligne de CV.** *« Comparaison d'une représentation DINOv2 et d'un réseau entraîné de zéro avec peu d'étiquettes : [x] contre [y] % sur [N] photos collectées par l'équipe. »*

---

## 3. Ce qui fait l'actualité : durable ou passager ?

| Tendance | Signaux observés | Notre lecture **[Inférence]** |
|---|---|---|
| **Réseaux en boucle** | Deux articles dans le fil populaire d'alphaXiv ; [analyse de S. Raschka](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and) ; nombreux modèles convertis sur Hugging Face ; [synthèse](https://www.preprints.org/manuscript/202610.1404) retenant 557 articles | **Idée durable, bruit passager.** Elle date au moins de [2018](https://arxiv.org/abs/1807.03819), et de 2013 pour les images |
| **Évaluation rigoureuse, incertitude** | [Prix NeurIPS 2026](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) : un article distingué montre qu'un seul choix de protocole peut inverser jusqu'à 26 % des conclusions | **Durable.** C'est aussi ce que le cours note |
| **Distillation** | Nemotron-Cascade, primé à NeurIPS 2026 : l'élève dépasse son maître sur trois tests de code | **Durable.** Soutient le sujet actuel |
| **Modèles de tableaux préentraînés** | Flux régulier d'articles en 2026 ; nouvelle version de TabPFN | **Durable**, plus discret |
| **Modèles de décision typés** | 28 articles entre le 19 et le 24 septembre, selon un [audit](https://arxiv.org/abs/2609.32160) **[Résumé seul]** | **Incertain.** L'audit n'a pas trouvé d'avantage de précision propre à ce format |
| **Agents, auto-amélioration** | Dominent alphaXiv et Hugging Face ; un message très partagé pendant NeurIPS parle de « bulle » | **Durable comme domaine, instable dans ses recettes.** Trop coûteux ici |
| **Modèles du monde, robotique** | Très présents sur alphaXiv | **Durable**, hors de portée de 6 Go |
| **Modèles compressés en local** | [The Batch n° 381](https://www.deeplearning.ai/the-batch/issue-381), nombreuses versions compressées sur Hugging Face | **Durable**, mais question déjà très étudiée |

**À propos du battage sur les boucles.** L'usage de cette technique dans GPT-6 Astra reste une rumeur selon [Clouded Judgement](https://cloudedjudgement.substack.com/p/clouded-judgement-9426-recurrent), qui y voit un ajustement plutôt modeste. Un [billet critique](https://flowtivity.ai/blog/recurrent-looped-transformer-debunked/) rapporte une variante qui ne fait pas mieux que la version classique **[Extrait]**. À l'oral, présentez donc le sujet comme une question ancienne redevenue centrale, pas comme « la technique de GPT-6 ».

**Côté stages.** Deux annonces lues en entier :

- [Zenithon](https://zenithon.ai/careers/machine-learning-intern) demande des modèles entraînés soi-même et un projet écrit jusqu'au résultat.
- [Apple, Paris](https://jobs.apple.com/en-us/details/200697019-2911/internship-machine-learning-research) vise des doctorants en fin de thèse, donc pas ce groupe, mais cite la capacité à formuler un problème et à concevoir un plan d'expériences.

Deux annonces ne font pas une statistique. Elles vont dans le même sens : la démarche compte plus que le score.

---

## 4. Liste longue

| # | Question | Décision |
|---|---|---|
| 1 | Répéter ou ajouter des couches quand on a peu d'images ? | **Retenue (A)** |
| 2 | TabPFN ou arbres face aux étiquettes fausses ? | **Retenue (B)** |
| 3 | Confiance d'un modèle de décision sur texte abîmé ? | **Retenue (C)** |
| 4 | Représentation figée ou petit réseau, sur nos photos ? | **Retenue (D)** |
| 5 | Un détecteur d'images générées reconnaît-il l'IA ou la compression JPEG ? | Déjà traité : [Grommelt et al.](https://arxiv.org/abs/2403.17608) (tableaux 2 et 4), puis [FutureBench](https://arxiv.org/abs/2612.30021) avec 14 détecteurs |
| 6 | Un modèle compressé fait-il les mêmes erreurs que l'original ? | Très encombré ; l'écart se confond facilement avec le [bruit du logiciel](https://arxiv.org/abs/2611.15671) **[Résumé seul]** |
| 7 | TabPFN garde-t-il son avantage quand les données augmentent ? | Déjà mesuré sur 8 jeux, 5 graines ([2612.25964](https://arxiv.org/abs/2612.25964), p. 9) |
| 8 | Que se passe-t-il si on change le nombre de répétitions après l'entraînement ? | Déjà étudié ([2608.04879](https://arxiv.org/abs/2608.04879), tableau 2) ; bonne extension de A |
| 9 | Apprentissage fédéré ou centralisé avec des données hétérogènes ? | Question classique ; beaucoup de réglages pour un résultat attendu |
| 10 | Un réseau s'appuie-t-il sur la texture ou sur la forme, vu par les ondelettes ? | Proche de l'expertise d'un seul membre ; difficile à défendre à trois |
| 11 | Le français coûte-t-il plus de « jetons » que l'anglais, et est-il moins bien traité ? | Le coût se compte sans expérience de ML ; la qualité se confond avec les données d'entraînement |
| 12 | Une IA qui note des réponses a-t-elle des biais ? | Actuel, mais très étudié et peu fiable avec de petits modèles locaux |
| 13 | Quel cadre logiciel rend un agent plus fiable ? | Pas de budget d'API ; trop de facteurs changent ensemble |
| 14 | Un petit modèle du monde apprend-il mieux qu'un modèle de pixels ? | Trop lourd pour 6 Go et difficile à évaluer proprement |

Les rejets 9 à 14 reposent sur notre jugement, pas sur une recherche bibliographique complète. **[Inférence]**

---

## 5. Pilote : continuer ou arrêter

**12 entraînements sur CIFAR-10 :** Distinct, Boucle et Étroit × 500 et 45 000 images × 2 graines, réservées au pilote. Durée estimée : 1 à 2,5 heures. **[Inférence]** Mesures sur la **validation**, jamais sur le test.

| Vérification | Continuer si | Sinon |
|---|---|---|
| Durée (Distinct, Boucle) | ≤ 15 min | 15 à 25 min : supprimer la confirmation EuroSAT. Plus de 25 min : revenir au sujet actuel ou à B |
| Mémoire graphique | ≤ 5 Go | Réduire la largeur des quatre réseaux de la même façon |
| Boucle s'entraîne bien | ≥ 99 % sur ses 500 images d'entraînement | Corriger normalisation ou vitesse, un seul nouvel essai ; puis arrêt |
| Référence crédible | Distinct entre 85 et 97 % avec 45 000 images | En dessous : revoir la recette. Au-dessus : tâche trop facile |
| Bruit entre graines, à 500 images | Les deux valeurs de Δ diffèrent de 2 points au plus | Passer à 8 graines à cette taille, ou commencer à 1 000 images |

**Règles fixées d'avance**

- Le sens de Δ n'est **pas** un critère d'arrêt. Abandonner parce que Boucle perd reviendrait à choisir son résultat.
- Deux graines donnent une idée grossière du bruit, pas une conclusion.
- Si une vérification échoue, on change le plan ou le sujet, pas le seuil.

**Pourquoi les autres perdent.** Le sujet actuel est aussi rigoureux, mais plus long à expliquer et plus proche d'un travail existant. B se défend moins bien à trois. C a déjà son article. D a une réponse trop prévisible.

---

## 6. Sources et limites

**Consulté.** Fil populaire d'alphaXiv (30 jours), arXiv, programme et prix de NeurIPS 2026, tendances de Hugging Face, Raschka, The Batch, Interconnects, Clouded Judgement, fiches officielles des données et modèles, annonces de stage.

**Accès incomplets**

- **X (Twitter) :** service indisponible pour presque toutes nos recherches ; seule une recherche sur NeurIPS 2026 a abouti. Ce signal pèse donc peu.
- **Interconnects** (4 novembre) : article en partie payant.
- **Annonces vues en extrait seulement**, donc non utilisées comme preuves : Scale AI, BNP Paribas, Inria.
- **Textes en boucle :** pour 2609.19107, nous avons lu le texte, pas vérifié les figures.

**Travaux repérés mais non ouverts**

- *Pour A :* rien de connu en attente. Relecture du 28 décembre : 2101.05650, 2606.18524, 2610.24602, 2605.10661 et 2612.06303 (Grimalt) ont été consultés sur les passages utiles. Aucun ne fait varier le nombre d'images pour comparer blocs répétés et blocs distincts.
- *Pour B :* 2609.32976, 2605.21288, 2606.14965 (bruit d'étiquettes dépendant des données), 2612.31665. **À lire avant de choisir B.** [2612.12150](https://arxiv.org/abs/2612.12150) **[Résumé seul]** étudie déjà des tableaux contenant des erreurs, en régression.

**Non vérifié**

- Aucune durée ni mémoire mesurée sur la machine.
- Taille réelle de l'effet sur de petites images : inconnue.
- Licence de CIFAR-10 : non trouvée.
- EuroSAT : des images voisines peuvent se retrouver des deux côtés de la séparation. À signaler comme limite.
- La plupart des articles de 2026 cités sont des prépublications, donc pas forcément relues par des pairs.
- La date de rendu n'étant pas connue, elle n'entre pas dans les notes.
