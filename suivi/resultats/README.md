# Résultats : commencer ici

État au 28 décembre 2026.

## À savoir avant de lire

**Partout où il est écrit « flash », c'est le code des auteurs de FlashAttention, pas le kernel écrit par Armand.**
C'est vrai de nos mesures comme de ses dernières courbes. Son kernel (commit `0d47035`) n'apparaît dans aucun résultat.

## Le résultat principal

[5_budget_de_temps](5_budget_de_temps/) : à temps égal (vers 300 ms), flash permet une image plus grande que la naïve et gagne 3,5 points d'IoU sur les petites classes.

## Les cinq expériences

| Dossier | Question | Attention | Peut-on s'en servir ? |
|---|---|---|---|
| [1_attention_seule](1_attention_seule/) | Retrouve-t-on les résultats du papier ? | naïve, flash (auteurs) | Oui, comme référence (code des auteurs) |
| [2_reseau_complet](2_reseau_complet/) | Dans un vrai réseau, que gagne-t-on en temps et mémoire ? | naïve, SDPA, flash (auteurs) | Oui (les temps de la naïve dépendent de N) |
| [3_precision_selon_resolution](3_precision_selon_resolution/) | Une image plus grande donne-t-elle un meilleur résultat ? | SDPA | Oui (l'attention ne change pas l'IoU) |
| [4_entrainement](4_entrainement/) | Combien coûte l'entraînement ? Obtenir un petit modèle entraîné | calibration : les trois | Calibration : oui. Modèle : pas encore entraîné |
| [5_budget_de_temps](5_budget_de_temps/) | À temps égal, plus de détail avec flash ? | naïve, flash (auteurs) | Oui |

`_technique/` : mesures brutes, scripts et ancienne page. Rien à y lire.

## Problèmes ouverts

- **Notre kernel n'est mesuré nulle part.** Tout ce qui est « flash » est le code des auteurs (vérifié fichier par fichier). Le nôtre est au commit 0d47035.
- **Aucun modèle entraîné.** L'entraînement avec SDPA a été arrêté : l'attention à utiliser n'avait pas été choisie ensemble.
- **Backward des auteurs non sûr.** Concurrence d'écriture sur dQ dans la version de juin 2022 : ne pas entraîner avec sans le correctif.
- **Gain modeste et pas en temps réel** (environ 3 images par seconde avec EoMT-L).
- **Écart avec le sujet.** Segmentation sur Cityscapes au lieu de la détection de panneaux (TT100K ou GTSDB).

## À faire, dans l'ordre

1. Vérifier notre kernel sur T4 (compilation, justesse, EoMT) *(avant tout le reste)*
2. Mesurer notre kernel à côté de celui des auteurs : temps, mémoire, longues séquences *(après la vérification)*
3. Rapport et soutenance
