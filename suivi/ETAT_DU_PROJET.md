# Projet FlashAttention : où on en est

État au **28 décembre 2026**. Résultats détaillés : [pages HTML](FlashAttention/application/docs/index.html).

## L'objectif

Reproduire FlashAttention (Dao et al., 2022), puis montrer sur des images de conduite qu'une attention fusionnée permet, à temps de calcul égal, une résolution plus haute et une meilleure détection des petits objets.

## Ce qu'on a

| Expérience | Résultat | Attention |
|---|---|---|
| Attention seule | accélérations et mémoire proches du papier ou au-dessus, sauf forward avec masque et dropout | flash des auteurs |
| Réseau complet | mémoire bien plus faible ; SDPA plus rapide que flash | naïve, SDPA, flash des auteurs |
| Précision | meilleur IoU en 1536×768 (82,3), baisse au-delà | SDPA |
| **À temps égal (résultat principal)** | vers 300 ms, naïve 1024×512 contre flash 1280×640 : +3,5 points d'IoU sur les petites classes, +1,6 de mIoU ; page et vidéo | naïve, flash des auteurs |
| Entraînement | coût par pas : naïve 10,1 s, flash 7,0 s, SDPA 5,1 s | les trois |

## Problèmes ouverts

- **Notre kernel n'est mesuré nulle part.** Tout ce qui est « flash » est le code des auteurs (vérifié fichier par fichier). Le nôtre est au commit 0d47035.
- **Aucun modèle entraîné.** L'entraînement avec SDPA a été arrêté : l'attention à utiliser n'avait pas été choisie ensemble.
- **Backward des auteurs non sûr.** Concurrence d'écriture sur dQ dans la version de juin 2022 : ne pas entraîner avec sans le correctif.
- **Gain modeste et pas en temps réel.** Visible surtout sur les contours et les objets lointains ; environ 3 images par seconde avec EoMT-L.
- **Écart avec le sujet.** Segmentation sur Cityscapes au lieu de la détection de panneaux (TT100K ou GTSDB).

La liste cochable est dans [TODO.md](TODO.md).

## À faire, dans l'ordre

1. Vérifier notre kernel sur T4 (compilation, justesse, EoMT) *(avant tout le reste)*
2. Mesurer notre kernel à côté de celui des auteurs : temps, mémoire, longues séquences *(après la vérification)*
3. Rapport et soutenance, à partir de `results/5_budget_de_temps/`
4. Optionnel : entraîner un petit modèle (pas avec le backward des auteurs sans le correctif dQ) ; images de drone

## Où sont les choses

- `FlashAttention/`, branche `application` : le code et les pages. **Les sessions E et F ne sont pas encore commitées.**
- `results/` : les mêmes résultats par expérience, hors du dépôt.
- `cours/index.html` : le cours.

## Commandes

```bash
cd FlashAttention
git add application
git commit -m "Add the same-time-budget comparison: results, page and video"
git push -u origin application
```
