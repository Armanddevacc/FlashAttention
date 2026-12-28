# 1. L'attention seule

**Question.** Retrouve-t-on les gains du papier FlashAttention, hors de tout réseau ?
**Qui.** Mesures d'Armand sur T4 et A100, commit `13a94fa`. Justesse : notre session A.
**« flash » =** code des auteurs.

## Accélération sur T4
![](acceleration_T4.png)

Sans masque : au niveau du papier ou au-dessus. Avec masque et dropout, le forward reste 28 à 35 % sous le papier à 1 024 et 2 048 tokens.

## Accélération sur A100
![](acceleration_A100.png)

En forward + backward, à partir de 1 024 tokens : au niveau du papier ou au-dessus.

## Mémoire
![](memoire.png)

Comme prévu : à 4 096 tokens, 3,1 Go pour la naïve contre 73 Mo pour flash.

## Justesse
![](justesse.png)

L'erreur de flash est au plus 0,43 fois celle de la naïve en fp16 (critère : au plus 2 fois).
