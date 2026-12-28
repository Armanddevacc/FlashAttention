# 4. Entraînement d'EoMT-S (session C, arrêtée)

**Le résultat principal n'en a pas besoin :** la comparaison à temps égal (dossier 5) utilise EoMT-L déjà entraîné.

**À quoi ça sert.** Obtenir un **petit** modèle entraîné sur Cityscapes, assez rapide pour la démo sur vidéo, et mesurer son IoU.
La session B n'a évalué que le grand modèle, trop lent pour le budget de 100 ms.

## Coût d'un pas d'entraînement (mesuré au début de la session)

| Attention | Temps par pas | Mémoire max | Époques possibles en 8 h |
|---|---|---|---|
| naïve | 10,1 s | 9 181 Mio | 13 |
| flash (auteurs) | 7,0 s | 1 801 Mio | 20 |
| SDPA | 5,1 s | 1 793 Mio | 27 |

Flash est 1,4 fois plus rapide que la naïve et prend 5 fois moins de mémoire.

## L'entraînement lui-même

Arrêté le 27 décembre pendant la première époque : il tournait avec SDPA, un choix non décidé par Titouan et Armand.
**Il n'y a donc pas encore de modèle entraîné.** L'attention à utiliser reste à choisir.
