# 2. Dans un réseau complet (EoMT, tailles S, B, L)

**Question.** Quand l'attention est dans un vrai modèle de segmentation, que gagne-t-on ?
**Qui.** Session A, T4, fp16, une image à la fois. **« flash » =** code des auteurs.

## Mémoire : fiable
![](memoire.png)

À 2048×1024, flash prend 3,6 à 4,5 fois moins de mémoire que la naïve. La naïve échoue sur L en 2560×1280.

## Temps par image
![](temps_par_image.png)

- **Fiable :** flash (bleu) et SDPA (vert). SDPA est toujours plus rapide.
- **Fiable :** la naïve (orange), version `matmul`. Dans le réseau, N est toujours un multiple de 8 plus 5, et la naïve est alors plus lente sur T4. C'est pourquoi elle est 1,6 fois plus lente ici à 12 805 tokens que dans le test ci-dessous à 12 800. Le rapport « naïve / flash » dépend donc de N.

## Longues séquences (plusieurs images mises bout à bout)
![](longues_sequences.png)

La naïve manque de mémoire à 25 600 tokens, flash non. En temps, flash n'est pas plus rapide que la naïve dans ce test.
