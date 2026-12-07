# Projet DPO : plan de travail

**Papier n°8** : *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
(Rafailov, Sharma, Mitchell, Ermon, Manning, Finn, NeurIPS 2023), arXiv:2305.18290.
**Date limite** : 14 décembre, 23h59 (il reste 7 jours à partir du 7 décembre).
**Inscription** : mail à Alexandre Allauzen et Paul Caillon avec le titre **et le numéro (8)** du papier.

## 0. Ce que demandent les consignes

| Exigence | Ce qui la couvre |
|---|---|
| Lire et analyser le papier | §1 (résumé) et §4 (analyse critique) |
| Implémenter au moins un algorithme | Perte DPO et boucle d'entraînement écrites par nous (§2) |
| Petite étude expérimentale sur 1 ou 2 dimensions, 1 ou 2 figures | §3 : balayage de β (frontière récompense/KL) et bruit sur les étiquettes |
| Soutenance orale de 10 min | §5 |
| Rapport de 6 pages max | §6 |
| **Section obligatoire sur l'usage d'assistants IA** | §6.7 |

La notation porte sur : la clarté, la justification des choix expérimentaux, la critique, une implémentation propre. **Pas** de grosses expériences.

## 1. Le papier en bref (contenu de la partie « résumé »)

1. **Problème.** Le RLHF classique (SFT, puis modèle de récompense Bradley-Terry, puis PPO avec pénalité KL) est complexe, instable et coûteux : il faut 4 modèles en mémoire et échantillonner pendant l'entraînement.
2. **Idée clé.** Pour l'objectif RL régularisé par KL, la politique optimale a une forme fermée :
   π*(y|x) = π_ref(y|x) · exp(r(x,y)/β) / Z(x).
   En l'inversant, r(x,y) = β log(π(y|x)/π_ref(y|x)) + β log Z(x). Si on injecte cette expression dans Bradley-Terry, **Z(x) disparaît**.
3. **Perte DPO.**
   L = −E[ log σ( β log(π_θ(y_w|x)/π_ref(y_w|x)) − β log(π_θ(y_l|x)/π_ref(y_l|x)) ) ]
   C'est une simple classification binaire sur des paires de préférences : pas de modèle de récompense explicite, pas d'échantillonnage, pas de PPO.
4. **Gradient (§4).** Il augmente la vraisemblance de y_w et diminue celle de y_l, pondéré par σ(r̂(y_l) − r̂(y_w)) : les exemples que le modèle implicite classe mal pèsent davantage. Sans cette pondération, le modèle dégénère (ablation « unlikelihood »).
5. **Théorie (§5).** Toute classe d'équivalence de récompenses (à une fonction de x près) peut être représentée par une reparamétrisation de la forme β log π/π_ref, donc pas de perte de généralité. Le papier explique aussi l'instabilité de PPO (normalisation de l'avantage, variance).
6. **Expériences.** (a) Sentiment contrôlé sur IMDb (GPT-2-large, récompense « vérité terrain » donnée par un classifieur) : la frontière récompense/KL de DPO domine PPO. (b) Résumé TL;DR et (c) dialogue Anthropic-HH : taux de victoire évalués par GPT-4, DPO ≥ PPO, validation humaine de GPT-4 comme juge.
7. **Hyperparamètres** (annexe B) : β = 0,1 (0,5 pour TL;DR), batch 64, RMSprop, lr 1e-6, warmup linéaire sur 150 pas.

## 2. Implémentation

### Choix : reproduire **l'expérience IMDb « sentiment contrôlé »** à petite échelle
Pourquoi : c'est la seule expérience du papier qui a une **récompense vérité terrain calculable** (pas besoin de GPT-4 ni d'annotateurs). On peut donc mesurer exactement la récompense et le KL, ce qui donne des figures interprétables avec peu de calcul.

### Pipeline (réduit par rapport au papier)
| Étape | Papier | Nous |
|---|---|---|
| Modèle de base | gpt2-large (774M) | **gpt2** (124M), éventuellement gpt2-medium si on a un GPU |
| SFT | 1 epoch sur les critiques IMDb | 1 epoch sur environ 10 à 20k critiques |
| Prompts | préfixes de 2 à 8 tokens | idem |
| Génération des paires | 4 complétions × 25k préfixes, 6 paires par préfixe | 4 complétions × environ 2 à 5k préfixes |
| Récompense vérité terrain | siebert/sentiment-roberta-large-english | idem, ou `distilbert-base-uncased-finetuned-sst-2-english` (plus léger) |
| DPO | β = 0,1, RMSprop, lr 1e-6 | idem pour la référence ; lr ajusté si besoin (à justifier) |

### Code à écrire nous-mêmes (cœur noté)
- `dpo/data.py` : préfixes IMDb, génération des complétions, étiquetage des paires avec le classifieur.
- `dpo/sft.py` : fine-tuning supervisé du modèle de base.
- `dpo/loss.py` : **perte DPO** (log-probabilités par séquence sur les tokens de réponse uniquement, masquage du prompt et du padding) et récompenses implicites.
- `dpo/train_dpo.py` : boucle d'entraînement, modèle de référence figé, journalisation (perte, précision des récompenses implicites, marges).
- `dpo/eval.py` : génération sur des prompts de test, récompense moyenne, **KL(π_θ‖π_ref) estimé par échantillonnage** (somme sur les tokens de log π_θ − log π_ref).
- Tests unitaires : la perte vaut log 2 quand π_θ = π_ref ; le signe du gradient est correct ; le masquage est correct.

On peut comparer avec `trl.DPOTrainer` pour vérifier, mais l'implémentation présentée doit être la nôtre.

## 3. Étude expérimentale (2 dimensions, 2 figures)

### Figure 1 : effet de β, frontière récompense/KL (reproduction de la Fig. 2 gauche du papier)
- β ∈ {0,01 ; 0,05 ; 0,1 ; 0,5 ; 1}, plusieurs points de contrôle par run.
- Axe x : KL(π‖π_ref) ; axe y : récompense moyenne du classifieur.
- Références : modèle SFT (point de départ), **Preferred-FT** (SFT sur y_w uniquement, gratuit à implémenter) et éventuellement **best-of-N** sur le SFT.
- Question : β contrôle-t-il vraiment le compromis attendu par la théorie ? DPO domine-t-il Preferred-FT ?

### Figure 2 : robustesse au bruit sur les préférences
- On inverse une fraction ε ∈ {0 ; 0,1 ; 0,2 ; 0,3 ; 0,4} des paires, à β fixé (0,1).
- Axe x : ε ; axe y : récompense finale (et précision des récompenses implicites sur des paires de test propres).
- Motivation : les vraies préférences humaines sont bruitées (accord inter-annotateurs d'environ 65 à 75 % dans le papier). DPO, qui est une simple classification, est-il sensible au bruit ? C'est un angle critique absent du papier (les travaux qui ont suivi, comme cDPO et IPO, l'abordent).

*Alternative à la figure 2 si on manque de temps* : la dynamique d'entraînement, avec log π(y_w) et log π(y_l) au fil des pas. On montre le phénomène connu où **les deux** vraisemblances baissent, ce qui alimente bien la critique.

Pour chaque configuration : 2 ou 3 graines si le budget le permet, avec des barres d'erreur.

## 4. Analyse critique (à partir des questions guides)
- **Points forts** : dérivation élégante et simple, implémentation en environ 10 lignes, gain énorme en coût et en stabilité, adopté massivement (Zephyr, Llama 3, etc.).
- **Limites et expériences manquantes** :
  - Données de préférence **hors politique et figées** : pas d'exploration, risque de sur-apprentissage (la perte peut pousser les ratios vers ±∞ quand les préférences sont déterministes ; analyse d'IPO, Azar et al. 2023).
  - Évaluation par GPT-4 comme juge : biais de longueur, de position et de style. Nombre limité de graines et de modèles (≤ 6B).
  - Comparaison avec PPO : le PPO de base est peut-être mal réglé (le papier l'admet pour Anthropic-HH).
  - Pas d'étude du bruit dans les préférences ni de l'effet de la taille des données.
  - Baisse de log π(y_w) observée en pratique.
- **Généralisation** : le principe (la politique comme modèle de récompense implicite) a engendré toute une famille de méthodes : IPO, KTO, ORPO, SimPO, DPO en ligne et itératif.
- **Avis honnête** sur la clarté de l'écriture.

## 5. Soutenance de 10 min (environ 9 diapos)
1. Titre, équipe (0,5 min)
2. Motivation : le pipeline RLHF et ses défauts (1 min)
3. L'astuce : forme fermée de π*, puis reparamétrisation de la récompense, puis Z(x) disparaît (2 min, diapo clé)
4. Perte et gradient DPO, intuition de la pondération (1 min)
5. Résultats du papier : IMDb, TL;DR, HH (1 min)
6. Notre implémentation et notre dispositif (1 min)
7. Figure 1 : β et frontière (1 min)
8. Figure 2 : bruit sur les étiquettes (1 min)
9. Critique et conclusion (1,5 min)
Faire une répétition minutée. Une slide de secours avec la dérivation complète pour les questions.

## 6. Rapport de 6 pages max (LaTeX, style NeurIPS ou ACL)
1. Introduction et contexte (0,5 p)
2. Méthode : dérivation de DPO (1,25 p)
3. Résumé des résultats du papier (0,5 p)
4. Notre implémentation : choix et écarts par rapport au papier, justifiés (0,75 p)
5. Expériences : dispositif, Fig. 1, Fig. 2, discussion (1,5 p)
6. Analyse critique (1 p)
7. **Usage des assistants IA (obligatoire)** (0,25 p) : quels outils, pour quelles tâches (par ex. recherche du papier, plan, aide au code ou au débogage, relecture), ce qui a été vérifié ou réécrit à la main. **Tenir un journal au fil du projet** (cette session de planification comprise) pour que la section soit exacte.
8. Références

## 7. Calendrier (7 au 14 décembre)

| Jour | Tâches |
|---|---|
| **Dim. 7** | Inscription par mail (papier n°8). Lecture du papier par toute l'équipe. Environnement et accès GPU. |
| **Lun. 8** | Données IMDb et SFT de gpt2. Perte DPO et tests unitaires. |
| **Mar. 9** | Génération des paires et étiquetage. Premier run DPO β = 0,1, vérification que la récompense monte. |
| **Mer. 10** | Balayage de β et référence Preferred-FT, puis **Fig. 1**. |
| **Jeu. 11** | Runs avec bruit sur les étiquettes, puis **Fig. 2**. Début du rapport (méthode, papier). |
| **Ven. 12** | Fin du rapport (expériences, critique, section IA). Diapos. |
| **Sam. 13** | Répétition à 10 min, relecture croisée, figures définitives. |
| **Dim. 14** | Marge, puis rendu avant 23h59. |

### Répartition suggérée (3 ou 4 personnes)
- A : données, SFT, génération et étiquetage des paires.
- B : perte DPO, entraînement, tests.
- C : évaluation (récompense, KL), figures, runs de balayage.
- D (ou partagé) : rapport, diapos, analyse critique, section IA.

## 8. Calcul
- Le conteneur de cette session a **4 CPU, 15 Go de RAM, pas de GPU** : il suffit pour écrire et tester le code (avec un tout petit modèle), pas pour les balayages.
- Ordre de grandeur sur un GPU T4 ou équivalent, avec gpt2 (124M) : SFT ≈ 15 min, génération et étiquetage ≈ 20 à 30 min, un run DPO ≈ 10 à 20 min, soit environ 10 runs en quelques heures.
- Options : cluster de l'école, Colab ou Kaggle (T4 gratuits).

## 9. Risques et parades
- **La récompense ne monte pas** : vérifier le masquage du prompt, le fait que π_ref est figé, le lr (1e-6 peut être trop faible pour gpt2 small ; justifier une valeur de 5e-6 à 1e-5).
- **Pas assez de calcul** : réduire le nombre de préfixes, utiliser distilbert comme récompense, 1 graine.
- **Manque de temps** : ne garder que la Fig. 1 (les consignes acceptent « une ou deux figures »).
