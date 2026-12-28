# TODO

État au 28 décembre 2026. Contexte : [ETAT_DU_PROJET.md](ETAT_DU_PROJET.md).

## Fait

- [x] Comparaison à temps égal, naïve contre flash, EoMT-L sur Cityscapes (session E)
- [x] Page avec curseur de budget : `results/5_budget_de_temps/page/index.html`
- [x] Vidéo de comparaison sur la séquence stuttgart_02 (session F)
- [x] Temps de la naïve dans le réseau : plus lente car N n'est pas un multiple de 8

## Maintenant

- [ ] Regarder la vidéo en entier
- [ ] Commiter et envoyer la branche `application` (commandes dans ETAT_DU_PROJET.md)
- [ ] Demander à Armand pourquoi son kernel a été remplacé par celui des auteurs
- [ ] Rapport et soutenance (date à connaître)

## Notre kernel (commit `0d47035`)

- [ ] Vérifier sur T4 : compilation, justesse du forward et du backward, EoMT
- [ ] Mesurer à côté de celui des auteurs : temps, mémoire, longues séquences

## Optionnel

- [ ] Entraîner un petit modèle (avec flash, après le correctif dQ `ea38d3d2`)
- [ ] Images de drone (UAVid), ce qui demande un entraînement
