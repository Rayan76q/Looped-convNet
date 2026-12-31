# « Peut-on apprendre d'une IA sans hériter de ses défauts ? » : pertinence, originalité, faisabilité

*Recherche du 28 décembre 2026. Aucun entraînement n'a été lancé.*

**Comment lire ce document.** Chaque fait est suivi de sa source. **[Inférence]** signale mon raisonnement, pas un résultat publié. **[Résumé seul]** signale un article dont je n'ai lu que le résumé. « Copier » veut dire : l'élève donne la même mauvaise réponse que l'enseignant.

---

## 1. Verdict

1. **Go, à condition de resserrer.** Le sujet est réel et actuel, mais les trois axes à égalité font trois projets.
2. **La question générale a déjà une réponse** : un élève copie une partie des erreurs, en corrige d'autres, et cela dépend de leur structure. Il ne faut pas la présenter comme une découverte.
3. **Je n'ai trouvé aucun article qui fasse tout le projet**, mais chaque axe a au moins un précédent proche.
4. **Le meilleur angle restant** est une mesure contrôlée : à matrice de confusion identique, quelle part de la copie vient de *l'image* et quelle part vient seulement de *la classe* ?
5. **CIFAR-10 avec un bon CLIP est trop facile.** Il faut EuroSAT en principal, et un CLIP plus faible sur CIFAR-10.

| Critère | Note | Pourquoi |
|---|---|---|
| Originalité | **2/5** | La mesure centrale et la comparaison « même taux d'erreur, autre structure » existent déjà ([Burns et al. 2023](https://arxiv.org/abs/2312.09390), fig. 8 et annexe E). Reste une combinaison et une décomposition propres. Suffisant pour un cours, pas pour revendiquer une nouveauté scientifique. |
| Pertinence scientifique | **4/5** | Sujet encore actif fin 2026, avec des résultats qui se contredisent (section 2). |
| Faisabilité | **4/5** pour le noyau, **2/5** pour les trois axes complets | Petites images et petit réseau. Le risque est le nombre de combinaisons, pas la mémoire du GPU. |
| Valeur CV | **3/5**, 4/5 si le dépôt est reproductible | Montre du protocole, des statistiques et de l'analyse d'erreurs. « J'ai distillé CLIP » seul est banal. |

---

## 2. Ce qu'on sait déjà

### Axe 1 : transmission

**Établi**

- **L'élève n'est pas une photocopie.** Avec un enseignant composé de 5 ResNet-56 et un élève ResNet-56 sur CIFAR-100, la meilleure stratégie d'augmentation n'atteint que « a modest 86% test agreement » ([Stanton et al. 2021](https://arxiv.org/abs/2106.05945), p. 7).
- **Il peut dépasser l'enseignant** : [Born-Again Networks](https://arxiv.org/abs/1805.04770), [Noisy Student](https://arxiv.org/abs/1911.04252). En vision, AlexNet (56,6 %) étiquette des images pour un élève construit sur DINO ViT-B/8, qui atteint 64,2 % (Burns et al., tableau 3, p. 40). Ces élèves sont pré-entraînés ou aussi grands que l'enseignant ; **le vôtre est petit et part de zéro**. Leur succès ne se transpose donc pas automatiquement. [Inférence]
- **Il copie quand même des erreurs.** Burns et al. mesurent l'accord élève-enseignant séparément quand l'enseignant a raison et quand il a tort (fig. 8, p. 13). C'est presque votre mesure centrale.
- **La distillation peut aggraver des faiblesses par classe.** [Lukasik et al. 2021](https://arxiv.org/abs/2106.10494) attribuent la baisse sur certains sous-groupes à des erreurs « transferred to and amplified by the student » (résumé et § 3.6). [Mohammadshahi et Ioannou](https://arxiv.org/abs/2410.08407) trouvent jusqu'à 41 % des classes significativement affectées. [Résumé seul]
- **La structure des erreurs compte à taux égal.** Burns et al. (annexe E.2, p. 44) fabriquent des étiquettes au même taux d'erreur mais de structures différentes. La généralisation « can vary wildly ». Les erreurs d'un modèle finissent par être apprises, alors qu'avec du bruit aléatoire « weak errors are not modeled ».

**Contesté : les erreurs structurées sont-elles pires pour la précision ?**

| Étude | Résultat |
|---|---|
| [CIFAR-10N](https://arxiv.org/abs/2110.12088), tableaux 2 et 9 (p. 8 et 23) | **Oui.** Entraînement standard, jeu « Worst » (40,21 % d'erreurs) : **77,69 %** avec le vrai bruit humain, **86,69 %** avec un bruit synthétique de même matrice de transition. L'écart est bien moindre sur CIFAR-100. |
| [Wu et al. 2023](https://arxiv.org/abs/2307.11978), p. 7 | **Oui.** Les erreurs que CLIP préfère dégradent plus que le hasard à fort bruit. Il s'agit de prompt tuning et de sondes linéaires, pas d'un élève entraîné de zéro. |
| [Gu et al. 2021](https://arxiv.org/abs/2107.11413), p. 2 et 9 | **Ça dépend.** Plus dur en classification binaire, mais plus *facile* que le hasard sur CIFAR-100. |
| [Rolnick et al. 2017](https://arxiv.org/abs/1705.10694), p. 1-4 | Les réseaux résistent à beaucoup de bruit, même biaisé vers les classes confondues, si les données sont assez nombreuses. |

**Étiquettes dures ou probabilités.** Les probabilités transmettent plus d'information, y compris sur des classes jamais montrées : c'est l'expérience du chiffre 3 de [Hinton et al. 2015](https://arxiv.org/abs/1503.02531) (p. 4). L'élève distillé peut aussi exagérer la confiance de l'enseignant ([Nagarajan et al.](https://arxiv.org/abs/2301.12923), résumé). Je n'ai pas trouvé de règle générale disant laquelle des deux formes transmet le moins d'erreurs. C'est donc une bonne question, mais secondaire.

### Axe 2 : diversité des enseignants

**Établi**

- Les modèles partagent des angles morts. Sur ImageNet, 12 classifieurs se trompent **tous** sur 6,91 % des images. Moyenner leurs sorties n'en récupère que **1 sur 3 456** ([Chauhan, décembre 2026](https://arxiv.org/abs/2612.08927), p. 1 et 8 ; préprint d'un auteur unique).
- Pour diversifier les erreurs, changer de **données d'entraînement** est plus efficace que changer d'architecture ou d'initialisation ([Gontijo-Lopes et al. 2022](https://arxiv.org/abs/2110.12899), p. 2).
- Même constat hors vision : sur un classement, les LLM donnent la même réponse 60 % du temps quand deux d'entre eux se trompent ([Kim et al. 2025](https://arxiv.org/abs/2506.07962), résumé).

**Contesté ou ouvert.** Un meilleur vote donne-t-il un meilleur élève ? Un travail théorique de novembre 2026 montre que les erreurs brutes des enseignants ne suffisent pas à prédire la valeur pour l'élève, car celui-ci en filtre une partie ([Li et Cai](https://arxiv.org/abs/2611.08959), p. 1). L'analyse porte sur des élèves linéaires.

### Axe 3 : correction par quelques vraies étiquettes

**Établi**

- Corriger des étiquettes ciblées peut être bien plus efficace que le hasard : « up to 4× » dans une simulation sur images naturelles et médicales ([Bernhardt et al. 2022](https://arxiv.org/abs/2109.00574), résumé).
- Un biais hérité d'un pré-entraînement peut être corrigé par des interventions assez légères sur les données de fine-tuning ([Wang et Russakovsky 2023](https://arxiv.org/abs/2303.06167)). [Résumé seul]
- Mélanger quelques étiquettes humaines et des pseudo-étiquettes de grands modèles pour un petit élève existe déjà : [ZeroMatch 2025](https://arxiv.org/abs/2502.12584) et [Nguyen et al. 2026](https://arxiv.org/abs/2605.00480).

**Contesté : qui faut-il corriger ?**

- Dans Nguyen et al. (tableaux 2 et 3), au 5ᵉ tour, l'entropie bat le hasard sur CUB200 (60,93 contre 58,09) mais **perd** sur FGVC-Aircraft (26,93 contre 30,84). Ces deux lignes n'utilisent que des étiquettes humaines.
- En estimation du regard, corriger les étiquettes peu confiantes n'est « no better than random replacement » ([Lewis et Fu 2026](https://arxiv.org/abs/2611.33014), p. 2).
- Sur un réseau de collaborations, vérifier 10 % des cas par incertitude trouve 80,3 % des erreurs, contre 13,6 % par désaccord, car les modèles partagent leurs lacunes ([2612.04373](https://arxiv.org/abs/2612.04373)). [Résumé seul]

Le désaccord est donc aveugle, par construction, aux erreurs communes.

---

## 3. Articles les plus proches

| Article | Ce qu'il fait déjà | Ce qui diffère dans votre projet |
|---|---|---|
| **[Weak-to-Strong Generalization](https://arxiv.org/abs/2312.09390)** (Burns et al., 2023) | Accord sur les erreurs de l'enseignant ; étiquettes de même précision mais de structure différente ; élève entraîné sur la vérité comme référence | Langage surtout. Les tâches NLP sont ramenées au binaire : une erreur y est forcément la même, donc pas de distinction « même erreur / autre erreur ». Élève pré-entraîné et *plus fort*. Le vôtre est faible, part de zéro, avec 10 classes. |
| **[CIFAR-10N](https://arxiv.org/abs/2110.12088)** (Wei et al., ICLR 2022) | Compare bruit réel et bruit synthétique de même matrice, avec 5 répétitions | Annotateurs humains ; mesure la précision, pas la copie d'erreurs sur des images nouvelles. |
| **[What Makes a Good Teacher?](https://arxiv.org/abs/2611.33014)** (Lewis et Fu, nov. 2026) | Compare 11 sources d'étiquettes, élève et protocole fixes, 3 graines ; teste correction ciblée contre hasard | Régression du regard, encodeurs pré-entraînés ; pas de copie de classe ni de bruit à matrice égale. |
| [ZeroMatch](https://arxiv.org/abs/2502.12584) (2025) | Petit élève, étiquettes d'IA et quelques vraies étiquettes | Propose une méthode visant le score, pas une analyse des erreurs. |
| [VLM as Weak Annotators](https://arxiv.org/abs/2605.00480) (2026) | Erreurs systématiques d'un VLM, étiquettes humaines, apprentissage actif | Étiquettes grossières, élève ViT-B/16, vise le score à budget fixé. |
| [Wu et al.](https://arxiv.org/abs/2307.11978) (2023) | Bruit issu de CLIP contre bruit aléatoire | Adapte CLIP lui-même ; pas d'élève séparé. |
| [MIND](https://arxiv.org/abs/2605.16081) (2026) | Formalise le « bruit induit par un modèle » | Méthode de correction, validée surtout en 3D. |
| [Boxes2Pixels](https://arxiv.org/abs/2604.11162) (2026) | Rapporte que des élèves classiques héritent des défauts de SAM (p. 2) | Segmentation industrielle ; propose une méthode. |

**Recherche d'un article « tout-en-un ».** J'ai interrogé alphaXiv, Lacuna et le web sur l'héritage d'erreurs, les pseudo-étiquettes CLIP, le bruit à taux égal, les ensembles et la correction active. Aucun article trouvé ne réunit les trois axes. Cela ne prouve pas qu'il n'existe pas. Dites « nous n'avons pas trouvé », jamais « personne n'a fait ».

---

## 4. Ce qui reste ouvert à votre échelle

1. **Séparer l'effet « classe » de l'effet « image »** dans la copie, pour un petit réseau entraîné de zéro sur des étiquettes CLIP. Je n'ai pas trouvé cette décomposition. C'est votre meilleure carte.
2. **Dans quel cas les erreurs structurées nuisent**, puisque CIFAR-10N et Gu et al. divergent selon la tâche.
3. **Un vote plus précis réduit-il la copie des erreurs partagées**, ou les rend-il plus consensuelles ?
4. **La correction ciblée vaut-elle mieux que le hasard** quand l'enseignant est sûr de lui et se trompe ?

**Intérêt pratique.** Entraîner sur des étiquettes de modèles est une pratique répandue.

- *Là où cela sert* : Noisy Student pseudo-étiquette 300 millions d'images et atteint 88,4 % sur ImageNet ([source](https://arxiv.org/abs/1911.04252), p. 1). [Voxel51](https://arxiv.org/abs/2506.02359) entraîne des détecteurs légers sans étiquette humaine.
- *Là où cela échoue* : des étiquettes automatiques bruitées laissent des détecteurs à un rappel nul sur certaines classes ; les filtrer en récupère jusqu'à 27 ([Griffin et Corso 2026](https://arxiv.org/abs/2606.30875), p. 2). Dans l'annotation de textes, des erreurs de LLM mènent à des conclusions fausses dans environ 31 % des hypothèses testées pour les meilleurs modèles ([LLM Hacking](https://arxiv.org/abs/2509.08825)). [Résumé seul]

---

## 5. Jeux de données et enseignants recommandés

### Précision zero-shot publiée

Source principale : [tableau officiel d'OpenCLIP](https://github.com/mlfoundations/open_clip/blob/main/docs/openclip_classification_results.csv).

| Enseignant (données de pré-entraînement) | CIFAR-10 | EuroSAT |
|---|---:|---:|
| CLIP RN50 (OpenAI) | **71,57 %** | 40,81 % |
| CLIP ViT-B/32 (OpenAI) | 89,83 % | **50,44 %** |
| ViT-B/32 (LAION-2B, `laion2b_s34b_b79k`) | 93,58 % | **48,06 %** |
| ViT-B/32 (MetaCLIP-400M) | 91,25 % | **52,39 %** |
| CLIP ViT-B/16 (OpenAI) | 90,77 % | 55,94 % |
| CLIP ViT-L/14 (OpenAI) | 95,59 % | 62,63 % |
| SigLIP ViT-B/16 (WebLI) | 92,34 % | 44,28 % |

L'article CLIP donne des valeurs proches mais différentes pour ViT-B/32 : 91,3 % et 49,4 % ([tableau 11, p. 43](https://arxiv.org/abs/2103.00020)). Les prompts et l'évaluation peuvent expliquer l'écart. **Mesurez donc vos propres chiffres.**

### CIFAR-10 est-il trop facile ?

**Oui avec les bons modèles.** ViT-L/14 ne laisserait qu'environ 440 erreurs sur 10 000 images de test. **Non avec RN50**, qui en laisserait environ 2 840. [Calcul à partir du tableau]

### Choix des données

| Jeu | Décision | Taille, accès, licence |
|---|---|---|
| **EuroSAT RGB** | **Principal.** Beaucoup d'erreurs, images 64×64, 10 classes | 27 000 images ; 95 Mo ; [MIT sur Zenodo](https://zenodo.org/records/7711810). Les auteurs disent avoir vérifié toutes les images plusieurs fois ([article](https://arxiv.org/abs/1709.00029), p. 4). |
| **CIFAR-10 + RN50** | **Second.** Mieux connu, et doté d'outils pour les images ambiguës | 50 000 + 10 000 images ; 163 Mo ; [page officielle](https://www.cs.toronto.edu/~kriz/cifar.html). **Je n'y ai pas vu de licence explicite.** |
| PathMNIST | **À écarter du noyau** | 107 180 images, 9 classes ; CC BY 4.0 ; 206 Mo en 28×28 mais 12,6 Go en 224×224 ([MedMNIST+](https://zenodo.org/records/10519652)) |

**Pourquoi écarter PathMNIST ?**

- CLIP ViT-B/32 n'obtient que 26,4 % sur la source NCT-CRC. Il faudrait des enseignants spécialisés : PLIP 54,02 %, QuiltNet 59,56 % ([Quilt-1M](https://arxiv.org/abs/2306.11207), tableau 9, p. 26). Ces chiffres ne portent pas sur les versions 28×28.
- Le jeu est biaisé : trois moyennes de couleur suffisent pour dépasser 50 % sur 9 classes ([Ignatov et Malivenko 2024](https://arxiv.org/abs/2409.11546), résumé). L'élève pourrait apprendre un raccourci de couleur.
- Il est difficile d'analyser des erreurs de tissus sans expertise.

### Trio d'enseignants pour l'axe 2

Prenez **ViT-B/32 OpenAI, LAION-2B et MetaCLIP-400M** sur EuroSAT. Même architecture, précisions voisines (48 à 52 %), données différentes : on compare la diversité sans la confondre avec la qualité. [Inférence] Évitez CLIP + RemoteCLIP « parce qu'il est spécialisé » : ses auteurs rapportent qu'il est moins bon que CLIP sur certains jeux et citent EuroSAT parmi ceux à basse résolution ([article](https://arxiv.org/abs/2306.11029), p. 10).

### Contamination des enseignants

- OpenAI n'a pas retiré les doublons avant l'entraînement. Sur ses jeux d'évaluation, le recouvrement est de 2,2 % en médiane et 3,2 % en moyenne ([CLIP](https://arxiv.org/abs/2103.00020), section 5).
- Les auteurs disent avoir « repeatedly queried performance on full validation sets » pendant le développement (p. 20). « Zero-shot » ne veut donc pas dire « jamais optimisé ».
- CIFAR-10 vient d'images du web : un recouvrement est plausible. Pour EuroSAT, je n'ai pas trouvé de mesure par enseignant.
- **Conséquence** : la contamination peut gonfler la précision de l'enseignant. Elle gêne moins votre mesure, qui porte sur ses erreurs. [Inférence] Déclarez-la comme limite.

---

## 6. Pièges et contrôles

### Le contrôle « élève entraîné sur les vraies étiquettes »

**Indispensable, mais insuffisant.** Il dit combien de fois l'élève ferait la même erreur *sans avoir vu l'enseignant*, parce que l'image est difficile. Mais il a trois limites [Inférence] :

- il est plus précis, donc il se trompe moins, donc il « copie » moins mécaniquement ;
- il ne sépare pas l'effet du bruit de l'effet de sa structure ;
- si la vérité terrain est fausse, les deux élèves peuvent avoir « tort » ensemble.

**Solution : une échelle de quatre élèves**, identiques sauf pour les étiquettes.

| Élève | Étiquettes | Ce qu'il isole |
|---|---|---|
| **V** | Vraies | Difficulté naturelle des images |
| **U** | Même *nombre* d'erreurs, images et mauvaises classes tirées au hasard | Effet du bruit seul |
| **M** | Étiquettes de l'enseignant **mélangées entre images de même vraie classe** | Biais de classe : matrice de confusion exactement identique |
| **E** | Étiquettes de l'enseignant | Biais de classe **et** lien avec l'image |

Donc : **M − U** mesure l'effet des confusions de classe, et **E − M** l'effet propre aux images. Mélanger les étiquettes à l'intérieur d'une classe conserve la matrice exactement, sans rien estimer.

> **Attention.** Si CLIP attribue plus souvent une mauvaise classe que la bonne à une vraie classe, M transmettra aussi cette erreur. Ce n'est pas un bug : c'est le biais de classe. Affichez le rappel de l'enseignant par classe.

### La mesure

Uniquement sur des **images de test jamais vues par l'élève**, là où l'enseignant se trompe :

- **Copie** = même mauvaise classe ;
- **Autre erreur** = une autre mauvaise classe ;
- **Correction** = bonne classe.

Les trois parts font 100 %. Le résultat principal est la **différence de copie entre élèves**, jamais le taux brut. Ajoutez la copie *parmi les seules erreurs de l'élève*, pour neutraliser les écarts de précision. Rapportez aussi ce qui se passe là où l'enseignant a raison : l'élève peut y créer de nouvelles erreurs.

### Autres pièges

| Piège | Contrôle |
|---|---|
| Accord dû au hasard ou à la précision | Comparer à V, U et M. En complément, la cohérence d'erreur κ de [Geirhos et al.](https://arxiv.org/abs/2006.16736) corrige l'accord attendu. |
| Vérité terrain fausse ou ambiguë | CIFAR-10 : au moins 54 erreurs validées sur 10 000 images de test ([Northcutt et al.](https://arxiv.org/abs/2103.14749), p. 4). Refaire l'analyse sans les images ambiguës selon [CIFAR-10H](https://github.com/jcpeterson/cifar-10h) (environ 50 avis humains par image). EuroSAT : relire à l'aveugle une centaine d'images. |
| Réglages faits avec les vraies étiquettes cachées | Fixer prompts, architecture, durée et critère d'arrêt **avant**. Même recette pour tous. Burns et al. avertissent (p. 12) qu'un arrêt précoce utilisant la vérité n'est pas une méthode valide. |
| Mémorisation des étiquettes d'entraînement | Mesure principale sur le test. Tracer la copie au fil des époques. |
| Enseignant mal calibré | CLIP l'est, d'après [Menghini et al.](https://arxiv.org/abs/2306.01669), p. 3-4. Pour les probabilités, fixer la température à l'avance et tester une seconde valeur. |
| Dur contre probabilités : deux changements à la fois | Mêmes images, même enseignant, même classe majoritaire. Seule la forme de la cible change. |
| Diversité confondue avec précision | Enseignants de précision voisine ; comparer le vote au *meilleur* enseignant, pas à la moyenne. |
| Axe 3 : la vraie étiquette suffit seule | Ajouter un élève entraîné **uniquement** sur le budget humain, et une sonde linéaire CLIP avec ce budget. |
| Images satellites voisines entre train et test | Je n'ai pas trouvé de découpage officiel dans le dépôt EuroSAT. Fixer et publier le vôtre ; signaler une possible proximité géographique. [Inférence] |
| Trop peu de répétitions | 5 graines par condition ; intervalle combinant images et graines, comparaisons appariées. Des milliers d'images ne remplacent pas plusieurs entraînements. |

---

## 7. Version finale recommandée

### Question resserrée

> **À taux d'erreur et matrice de confusion identiques, un petit réseau copie-t-il davantage les erreurs d'une IA quand elles dépendent de l'image, et quelques vraies étiquettes suffisent-elles à défaire cette copie ?**

Gardez la grande question comme titre d'accroche.

### Hypothèses à écrire avant les résultats

- **H1 (principale)** : la copie est plus forte pour E que pour M. *Réfutée si l'écart est nul ou négatif, avec un intervalle étroit.*
- **H2** : la copie est plus forte pour M que pour U.
- **H3** : E copie plus que V, donc la copie ne s'explique pas seulement par des images difficiles.
- **H4 (extension)** : à budget égal, corriger les cas incertains réduit plus la copie que corriger au hasard. *Les travaux existants divergent : un résultat nul est tout à fait possible.*

### Noyau minimal

- EuroSAT avec CLIP ViT-B/32 ; CIFAR-10 avec CLIP RN50.
- Élève : un ResNet-18 adapté aux petites images, sans pré-entraînement.
- 4 élèves (V, U, M, E) × 5 graines × 2 jeux = **40 entraînements**.
- Une figure centrale : copie / autre erreur / correction pour chaque élève.
- Analyse d'erreurs : matrices de confusion, et images copiées par les 5 graines.

Les étiquettes de l'enseignant se calculent une seule fois, puis se stockent. La mémoire de 6 Go devrait suffire pour ces images et ce réseau, mais **je n'ai mesuré aucun temps d'entraînement** : c'est l'objet du pilote.

### Extensions, dans cet ordre

1. **Correction** (EuroSAT seulement) : hasard contre incertitude, budgets de 1 % et 5 %, plus les deux références « budget seul ». Au plus 6 conditions entraînées × 5 graines = 30 entraînements ; la sonde linéaire est peu coûteuse.
2. **Diversité sans nouvel entraînement** : quelle part des erreurs est commune aux trois enseignants ? Que gagne le vote ? Entraîner un élève sur le vote seulement s'il reste du temps (5 entraînements).
3. **Probabilités** au lieu d'étiquettes dures : 5 entraînements par jeu.

### À abandonner

- Les trois axes à égalité et toutes leurs combinaisons.
- Le jeu médical.
- CIFAR-10 avec un CLIP puissant comme expérience principale.
- La sélection par désaccord comme stratégie phare : elle ne voit pas les erreurs partagées.
- Toute promesse de « supprimer les biais » ou de nouvelle méthode.

### Pour l'oral et le CV

- **Objection à préparer** : « Pourquoi ne pas utiliser CLIP directement ? » Une sonde linéaire sur CLIP ViT-B/32 atteint 97,0 % sur EuroSAT avec toutes les étiquettes ([CLIP](https://arxiv.org/abs/2103.00020), tableau 10, p. 40). Et, sur ce jeu, le zero-shot fait moins bien qu'un classifieur à **un exemple par classe** (p. 9-10). Réponse honnête : votre élève est un **banc d'essai** pour étudier la transmission, pas la meilleure solution pratique.
- **Phrase CV possible, à compléter avec vos résultats** : « Protocole contrôlé séparant biais de classe et biais liés à l'image dans la transmission d'erreurs de CLIP à un petit réseau ; 40 entraînements, 2 jeux de données, code reproductible. »

---

## 8. Pilote : critères go / no-go

**Contenu** : les deux enseignants, puis V, M et E sur EuroSAT avec 2 graines, soit 6 entraînements. Les seuils ci-dessous sont mes propositions. Fixez-les avant de regarder les résultats.

| Vérification | Go | Sinon |
|---|---|---|
| Erreurs de l'enseignant sur le test | Au moins 500 par jeu (marge d'environ ±4,4 points due aux images seules) | Prendre un enseignant plus faible |
| Précision de l'enseignant | Entre 45 et 80 %, et chaque classe est prédite au moins une fois | Changer d'enseignant ; ne pas régler les prompts sur le test |
| Élève V sur EuroSAT | Au moins 85 % | Corriger la recette d'entraînement avant toute conclusion |
| Mélange M | Matrice de confusion **strictement identique** à celle de E sur l'entraînement | Bug : arrêter |
| Temps du noyau | (durée mesurée d'un entraînement × 40) tient dans la moitié du temps disponible | Réduire les époques pour tous, ou garder un seul jeu |
| Stabilité | Variation entre graines assez faible pour viser un intervalle de ±5 points avec 5 graines | Ajouter des graines, retirer une extension |

**L'absence d'écart entre E et M n'est pas un no-go.** Si la mesure est précise, c'est un résultat. Le pilote juge si l'on *peut* répondre, pas si la réponse plaît. Ses images de test ne doivent pas servir à modifier les hypothèses.

**No-go réel** : après un changement d'enseignant et une correction de recette, V reste mauvais ou le noyau ne tient pas dans le temps.

---

## 9. Sources et limites de cette recherche

**Lus dans le PDF, sur les passages cités** (pas nécessairement en entier) : Burns, Stanton, Lukasik, CIFAR-10N, Gu, Rolnick, Wu, Lewis et Fu, Chauhan, Nguyen, Li et Cai, Gontijo-Lopes, CLIP, Quilt-1M, RemoteCLIP, EuroSAT, MedMNIST, Northcutt, Menghini, Hinton, Griffin et Corso, Boxes2Pixels, ZeroMatch, MIND.

**Surtout le résumé ou l'introduction** : Born-Again, Noisy Student, Nagarajan, Bernhardt, Kim, Geirhos, Mohammadshahi, Ignatov, Voxel51, CIFAR-10H, ainsi que tous ceux marqués [Résumé seul].

**Pages officielles consultées** : [OpenCLIP](https://github.com/mlfoundations/open_clip), [EuroSAT](https://github.com/phelber/EuroSAT), [Zenodo EuroSAT](https://zenodo.org/records/7711810), [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html), [MedMNIST](https://github.com/MedMNIST/MedMNIST), [NCT-CRC](https://zenodo.org/records/1214456), [CIFAR-10H](https://github.com/jcpeterson/cifar-10h), [licence du code CLIP (MIT)](https://github.com/openai/CLIP/blob/main/LICENSE).

**Non vérifié**

- Le temps d'entraînement et l'usage mémoire réels sur votre RTX 3060.
- Les précisions zero-shot sur *votre* découpage d'EuroSAT, et la précision de votre élève.
- Le recouvrement réel entre EuroSAT ou CIFAR-10 et les données de chaque enseignant.
- La licence de CIFAR-10, et celle des poids LAION-2B et MetaCLIP.
- Le barème exact et la date limite du cours.
- L'absence totale d'un article identique. Beaucoup de travaux de 2026 cités sont des préprints récents, à traiter avec prudence.
