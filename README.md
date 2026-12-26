<div align="center">

<sub>[English version](README.en.md)</sub>

# 🃏 Truco con señas

**Unas inteligencias artificiales aprendieron solas a jugar al truco en pareja. Nadie les dijo qué significa cada seña, y se inventaron su propio idioma.**

[![tests](https://github.com/francataldi/truco-senas/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/truco-senas/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![manos](https://img.shields.io/badge/manos%20jugadas-61%2C4%20millones-b5352c)

### [▶ Jugar en el navegador](https://francataldi.github.io/truco-senas/)

<a href="https://francataldi.github.io/truco-senas/"><img src="docs/img/demo.gif" alt="Animación de la demo: se reparte una mano de truco, el panel del idioma muestra qué quiere decir cada gesto según el lugar en la ronda, el jugador hace la seña que le sugiere la IA, su compañero contesta con otra, se juegan las primeras cartas y la mano termina con dos puntos para su pareja" width="900"></a>

<sub>No hay que instalar nada. Jugás en pareja con una IA de compañera, o mano a mano contra el bot que elijas, y ves en vivo qué piensa.</sub>

</div>

---

## En 30 segundos

- Cuatro jugadores artificiales jugaron **61 millones de manos** de truco entre ellos. Al principio tiraban cualquier cosa; al final le ganan **3 de cada 4 partidos** a un jugador programado con las reglas de alguien que sabe jugar.
- Antes de cada mano podían hacerle a su compañero uno de **8 gestos sin significado**, y se inventaron **un idioma que es una conversación**: el mismo gesto cambia de sentido según quién lo hace. "Boca a la izquierda" quiere decir "tengo un ancho o un siete bravo" en los tres primeros, y es cierto **el 100% de las veces**; en el último, "tengo un tres" (97%).
- Cuando los rivales podían espiar, **dos de los cuatro se callaron y el último aprendió a hablar en clave**: su gesto solo se entiende si se vio antes el de su compañero.
- Al jugador clásico le ganan sobre todo **apretándolo**: cantan seguido, a veces mintiendo, y el clásico se achica. Mano a mano, otra red neuronal le gana **83 de cada 100 partidos**.
- Entrenarlas **cuatro veces más casi no cambió nada**: la versión larga le gana a la corta el 51% de las veces, un empate.
- **Juegan a sacar puntos, no a ganar el partido.** Yendo 27 a 29, no querer el truco es perder en el acto, y la IA lo rechaza **43 de cada 100 veces**, casi como a 0 a 0. Probamos premiarla por ganar el partido en vez de por los puntos: rechaza bastante menos (28 de cada 100, en promedio de cinco semillas), pero no gana más partidos enteros.

## Si nunca oíste hablar de inteligencia artificial

Un programa común sigue reglas que escribió una persona: "si tenés 27 o más de envido, cantá envido". Acá no hay reglas. El programa **aprende probando**, como alguien que aprende truco solo, jugando miles de partidas y quedándose con lo que le hizo ganar.

Por dentro, cada jugador es una **red neuronal**: una fórmula enorme con unas 900.000 perillas que transforma lo que ve (sus cartas, lo que se jugó, el marcador, las señas) en una decisión (qué carta tirar, si cantar, si aceptar). Al principio las perillas están en cualquier lado y juega al azar. Después de cada tanda de manos, cada perilla se mueve un poquito en la dirección que hubiera dado más puntos.

```mermaid
flowchart LR
    A["Juega miles de manos<br/>contra copias de sí misma"] --> B["Mira cuántos puntos<br/>ganó o perdió cada decisión"]
    B --> C["Mueve un poquito sus perillas<br/>para repetir lo que salió bien"]
    C --> A
```

Eso se repitió 12.000 veces, unos 61 millones de manos, en unas cinco horas de cálculo. Se llama **aprendizaje por refuerzo**: nadie le muestra ejemplos de cómo se juega, solo le dice cuántos puntos sacó en cada mano. Ojo con ese detalle: el premio son los puntos de la mano, no ganar el partido, y en la [conclusión 7](#7-juegan-a-sacar-puntos-no-a-ganar-el-partido) se ve qué consecuencias tiene.

Las palabras técnicas que aparecen abajo están explicadas en el [glosario](#glosario-de-machine-learning-en-castellano).

## Las señas

En el truco de verdad los compañeros se hacen señas a escondidas: levantar las cejas es el ancho de espada, guiñar el ojo es el de basto. Si un rival las ve, se aprovecha.

Acá, antes de cada mano, cada jugador elige uno de 8 gestos: cejas, guiño, boca a la derecha, boca a la izquierda, labio mordido, lengua afuera, ojos cerrados y beso. **Ninguno significa nada de antemano.** Lo único que buscan las IA es ganar puntos; si los gestos les sirven para eso, tienen que inventarles un significado.

```mermaid
flowchart LR
    V["Un jugador hace un gesto"] --> C["Su compañero<br/>lo ve siempre"]
    V -. "1 de cada 5 veces" .-> R["Los rivales<br/>lo pescan"]
```

Las preguntas eran cuatro:

1. ¿Inventan un idioma, o los gestos quedan como ruido?
2. Si lo inventan, ¿qué significa cada seña?
3. ¿Qué pasa con ese idioma cuando los rivales espían?
4. ¿El idioma sale del juego, o de las ayuditas que les dimos al entrenarlas?

Todo lo que sigue sale de la **corrida larga**, la IA con señas entrenada 12.000 vueltas, que es la que juega en la demo. Donde un experimento solo se hizo con la **corrida corta** (3.000 vueltas), se aclara.

## Qué descubrimos

### 1. Se inventaron un idioma, y es una conversación: cada lugar de la ronda tiene su propio diccionario

Las señas se hacen en orden, empezando por el mano, y cada uno ve la seña de su compañero apenas la hace. Así que el tercero y el pie hablan **después** de haber visto lo que dijo su compañero:

```mermaid
flowchart LR
    M["1º mano<br/>pareja A"] --> S["2º segundo<br/>pareja B"] --> T["3º tercero<br/>pareja A"] --> P["4º pie<br/>pareja B"]
    M -. "el tercero ya vio<br/>la seña del mano" .-> T
    S -. "el pie ya vio<br/>la seña del segundo" .-> P
```

<p align="center"><img src="docs/img/posiciones_parejas_senas.png" alt="Tabla de colores de la IA con señas: para cada uno de los 8 gestos y cada lugar de la ronda (mano, segundo, tercero y pie), qué anuncia el gesto, qué tan seguido es cierto y qué tan seguido se usa" width="900"></p>

Mirando 20.000 manos al empezar el partido (80.000 señas), cada lugar de la ronda usa sus propios gestos, y **el mismo gesto quiere decir otra cosa según quién lo hace**. Entre paréntesis, qué tan seguido es cierto; una raya, que ese lugar no usa el gesto:

| Gesto | 1º mano | 2º segundo | 3º tercero | 4º pie |
|---|---|---|---|---|
| Boca a la izquierda | **ancho o siete bravo** (100%) | **ancho o siete bravo** (100%) | **ancho o siete bravo** (100%) | **su mejor carta es un tres** (97%) |
| Cejas | — | — | su mejor carta es un tres (50%) | **27 o más de envido** (99%) |
| Beso | un siete bravo (56%) | **30 o más de envido** (97%) | — | — |
| Guiño | ni ancho ni siete bravo (88%) | ni ancho ni siete bravo (92%) | — | — |
| Ojos cerrados | — | ni ancho ni siete bravo (93%) | — | a lo sumo un dos (90%) |
| Boca a la derecha | — | — | a lo sumo un dos (89%) | — |
| Labio mordido | — | — | — | ancho o siete bravo (63%) |
| Lengua afuera | — | ancho o siete bravo (53%) | — | — |

Para comparar, sin mirar ninguna seña: el 28% de las manos tiene un ancho o un siete bravo, en el 22% la mejor carta es un tres, en la mitad (50%) es un dos o algo peor, y el 25% tiene 27 o más de envido. Cada lugar tiene además un gesto para "no tengo nada" que usa la mayoría de las veces: el mano, guiño (77% de sus señas); el segundo, ojos cerrados (59%); el tercero, boca a la derecha (48%).

**¿Cuánto ayuda una seña?** Supongamos que tenés que adivinar cuál es la mejor carta de tu compañero, entre 7 tipos (un ancho, un siete bravo, un tres, un dos, y así). Sin ver ninguna seña, lo mejor que podés hacer es decir siempre "un tres", y acertás el **22%** de las veces. Mirando la seña y sabiendo quién la hizo, acertás el **38%** en promedio: el 36% con la del mano, el 31% con la del segundo y el 43% con la del tercero o la del pie, que son los que hablan más claro. Los especialistas lo miden en *bits*: acá, 0,57 bits por seña (el glosario explica qué son). Si se juntan las cuatro posiciones como si fueran un solo diccionario, da 0,43 bits y 34% de acierto: se pierde información, porque se mezclan significados distintos.

**El que habla después escucha primero.** Si el mano ya avisó con boca a la izquierda que tiene un ancho o un siete bravo, el tercero casi siempre contesta boca a la derecha (92%), que en ese caso ya no anuncia nada sobre sus cartas, y usa las cejas solo para avisar 30 o más de envido (94%). Si el mano no avisó nada, la boca a la derecha del tercero quiere decir "a lo sumo un dos" (100%) y las cejas, "un tres" (la mitad de las veces). Por eso la seña del tercero le dice más a su compañero, que sabe qué seña hizo él mismo, que a un rival que la pesca suelta: 0,79 bits contra 0,66.

Nadie les enseñó la convención humana y llegaron a algo parecido: hay una seña para las cartas bravas, otra para el tres y otra para el envido alto, como en una mesa de verdad. Avisar que la mano es floja también le sirve al compañero. Lo que no tiene una mesa de verdad es que el significado dependa del lugar en la ronda: eso lo inventaron ellas. **Para leer bien una seña hay que saber quién la hizo.**

**El marcador cambia poco el idioma.** La IA también ve el marcador. A 15 a 15, cada gesto del tercero y del pie quiere decir lo mismo que a 0 a 0, y "boca a la izquierda = ancho o siete bravo" se mantiene en los tres primeros lugares. El mano y el segundo cambian de palabras: el beso del mano deja de anunciar un siete bravo y pasa a ser otra forma de decir "nada" (lo hace el 43% de las veces), y el segundo cambia su gesto de "nada" de ojos cerrados a lengua afuera. A 15 a 15 la seña dice un poco menos, 0,51 bits por seña contra 0,57, pero la mayor parte de esa baja es del pie: usa más su gesto más vago, el labio mordido (54% de sus señas contra 36%), que ahí anuncia "ancho o siete bravo" menos de la mitad de las veces, y su seña pasa de 0,71 a 0,54 bits.

### 2. Las señas valen partidos

Para saber cuánto vale algo, se lo sacamos y medimos cuánto pierde. Los especialistas le dicen **ablación**. Pusimos a la IA contra una copia exacta de sí misma, que tiene que ganar la mitad de las veces, y a una de las dos le rompimos algo. Cada condición se jugó en 1.000 partidos, y **cada reparto se jugó dos veces con las parejas cambiadas de lugar**, para que las cartas no favorezcan a nadie.

<p align="center"><img src="docs/img/ablaciones.png" alt="Barras con margen de error: cuántos partidos de cada 100 pierde de más la IA con señas y la IA con espías si se le mezclan las señas del compañero, si hace siempre el mismo gesto, si se le mezclan todas las señas, si no espía o si ve las señas rivales cambiadas" width="760"></p>

Sin tocar nada gana el **50,2%** (entre 47,1% y 53,3%), como tiene que ser. Esto pasa cuando le rompemos algo a la IA con señas (las barras azules; las naranjas son la pareja con espías de la conclusión 4). Entre paréntesis va el **margen de error**: el valor real está casi seguro adentro, y con más partidos se achicaría.

| Qué le sacamos | Cuántos partidos de cada 100 pierde de más |
|---|---|
| Entender al compañero: sus señas le llegan mezcladas al azar | **17** (entre 14 y 20) |
| Señalar: hace siempre el mismo gesto | **18** (entre 15 y 21) |
| Todas las señas, propias y espiadas | **22** (entre 20 y 25) |
| Espiar: nunca ve las señas de los rivales | 4 (entre 0 y 7) |
| Creerle a lo espiado: ve las señas rivales, pero cambiadas | **6** (entre 3 y 9) |

Las señas valen mucho. Espiar suma poco, en el límite de lo que se puede distinguir de cero; lo curioso es que la IA sí le cree a lo que espía, y si se lo cambiamos, pierde.

### 3. Cada pareja inventa su propio idioma

<p align="center"><img src="docs/img/crossplay_crossplay.png" alt="Puntos con margen de error: cuántos partidos de cada 100 le ganan al jugador clásico las 5 parejas de la corrida corta con su compañero de siempre, con un compañero de otra pareja y con las señas del compañero mezcladas al azar" width="760"></p>

*Este experimento se hizo con la corrida corta y no se repitió con la larga.* Entrenamos 5 parejas por separado, de 800 vueltas cada una, cada una con su propia tirada de azar (su **semilla**). Con su compañero de siempre, cada una le gana al jugador clásico el **70%** (entre 68% y 72%). Si juntamos compañeros de parejas distintas, baja al **57%** (entre 55% y 59%), parecido a jugar con las señas del compañero mezcladas al azar (60%, entre 58% y 63%). Los diccionarios de dos parejas coinciden el 18% de las veces, cuando al azar darían 20%; pero si se reordenan los gestos para que encajen lo mejor posible, coinciden el 55%, contra un 35% que daría el azar con ese mismo reordenamiento: inventaron ideas parecidas con palabras distintas. Es lo que pasa con los idiomas: la palabra es arbitraria, lo que importa es que los dos la entiendan igual.

La corrida larga lo confirma por su cuenta: se entrenó de cero y eligió otras palabras. Para las cartas bravas usa boca a la izquierda; la corta usaba boca a la derecha para el ancho.

### 4. Con espías, dos se callan, uno habla claro y el pie habla en clave

<p align="center"><img src="docs/img/posiciones_parejas_espias.png" alt="Tabla de colores de la pareja entrenada con espías: el mano hace siempre el mismo gesto, el segundo alterna dos gestos que no dicen nada, el tercero usa dos gestos que anuncian su mejor carta y el pie usa tres gestos cuyo sentido depende de la seña del segundo" width="900"></p>

Entrenamos otra pareja con rivales que pescan la mitad de los gestos, en vez de uno de cada cinco. Una versión anterior de este README decía que con espías "se callan": venía de la corrida corta de esta pareja, que casi no decía nada sobre su mejor carta. Con el entrenamiento largo no se calló: cambió la forma de hablar, y **cada lugar de la ronda hizo algo distinto**.

- **El mano se calla del todo**: hace siempre lengua afuera.
- **El segundo tira una moneda**: hace boca a la izquierda o ojos cerrados, mitad y mitad, sin que tenga nada que ver con sus cartas ni con su envido.
- **El tercero habla claro**: boca a la izquierda es "a lo sumo un dos" (100%) y labio mordido, "un tres o mejor" (87%). Con su seña, adivinar su mejor carta pasa del 22% al 38%, casi tanto como con el tercero de la IA con señas (43%).
- **El pie habla en clave**: su gesto depende de la moneda que tiró su compañero, el segundo.

| Si el segundo hizo… | el pie hace… | y quiere decir |
|---|---|---|
| boca a la izquierda (la mitad de las veces) | labio mordido (85%) | nada: es su gesto de siempre |
| | cejas (15%) | mano floja: a lo sumo un dos (89%) |
| ojos cerrados (la otra mitad) | ojos cerrados (82%) | menos de 27 de envido (90%) |
| | labio mordido (15%) | **27 o más de envido (99,8%)** |
| | cejas (3%) | 30 o más de envido (71%) |

El mismo gesto, labio mordido, no dice nada o dice "tengo 27 o más de envido" según lo que haya hecho antes el segundo. El segundo lo sabe porque es su propia seña; un rival que pesca solo el gesto del pie, no. Medido en bits, lo que el gesto del pie dice sobre su envido vale 0,28 para su compañero y 0,13 para un rival que lo ve suelto: más de la mitad del mensaje queda escondida. Un rival que pescó las dos señas (le pasa una de cada cuatro veces) entiende lo mismo que el compañero. Funciona como una contraseña, y la moneda del segundo es la clave. Nadie se lo pidió; una explicación probable es que así esconden el envido de los espías.

**¿Les sirve?** Si a esta pareja se le mezclan las señas del compañero, pierde 10 partidos de cada 100 (entre 7 y 13; las barras naranjas de la conclusión 2). Para ver de dónde sale esa pérdida jugamos 1.000 partidos duplicados contra una copia sana, y lo comparamos con la misma prueba en la IA con señas:

| Sin entender al compañero, pierde por mano… | Pareja con espías | IA con señas |
|---|---|---|
| en total | 0,16 puntos (entre 0,12 y 0,19) | 0,21 puntos (entre 0,19 y 0,24) |
| por el envido | **0,07** (entre 0,04 y 0,11) | 0,04 (entre 0,02 y 0,06) |
| por irse al mazo de más | 0,03 | **0,12** |

En la pareja con espías, casi la mitad de lo que se pierde es el envido: con las señas mezcladas sigue cantando envido igual de seguido, pero acepta más (35% de los envidos que le cantan, contra 31%), y de los envidos que se juegan gana el 44%, cuando sin tocar nada gana la mitad. En la IA con señas, en cambio, solo una quinta parte es del envido, y la mayor parte se le va en irse al mazo de más.

Lo raro es que **hacer siempre el mismo gesto no les cuesta nada**: hasta ganan 3 partidos de cada 100 de más (entre 0 y 6). Una explicación probable es que con señas mezcladas el compañero cree mensajes falsos y juega mal, y con un gesto fijo simplemente no se entera de nada, igual que los espías. Por qué entonces no aprendieron a callarse del todo, no lo sabemos.

Juntando las cuatro posiciones como si fueran una sola, la seña dice 0,11 bits sobre la mejor carta (la corta decía 0,02): lo que dice el tercero queda tapado por el silencio de los otros dos. Mirando cada posición por separado, son 0,21.

### 5. El idioma no lo fabricaron las ayuditas

Al entrenarlas les dimos dos empujones chicos para que hablen y escuchen: un premio por hacer señas que dependan de la mano (el **bonus de información**) y una tarea extra de adivinar las cartas del compañero (la **cabeza auxiliar**). ¿Y si el idioma salió de ahí y no del juego? Para saberlo entrenamos tres parejas más, iguales en todo, sacándoles una ayuda, la otra o las dos. A eso se le dice **control**.

<p align="center"><img src="docs/img/diccionario_parejas_sin_sesgos.png" alt="Mapa de colores de la pareja de la corrida corta entrenada sin ninguna de las dos ayudas: para cada uno de los 8 gestos, qué tan seguido aparece cada rasgo de la mano (los anchos, los sietes bravos, algún tres, el envido alto) comparado con lo normal; rojo es más seguido y azul, menos" width="760"></p>

*Estos controles son de la corrida corta (3.000 vueltas), así que se comparan con la versión corta de la pareja principal; no se repitieron con el entrenamiento largo.*

| Pareja (corrida corta) | Con su seña, adivinás la mejor carta | Entender al compañero le vale |
|---|---|---|
| Con las dos ayudas (la principal) | 41% de las veces | 16 partidos de cada 100 |
| Sin el bonus de información | 37% | 14 |
| Sin la cabeza auxiliar | 27% | 14 |
| Sin ninguna de las dos (el diccionario de arriba) | 37% | 13 |

Sin ver la seña se acierta el 22%. **Las cuatro se inventaron un idioma y lo usan**, así que el idioma sale del juego. Las diferencias entre ellas no se pueden atribuir a las ayudas: hay una sola pareja de cada tipo, y entre parejas iguales con distinta semilla ya hay diferencias así de grandes.

### 6. Entrenar cuatro veces más casi no cambia nada

La corrida larga repite la corta con cuatro veces más vueltas. Pusimos a cada versión larga contra su versión corta en 2.000 partidos duplicados:

| Larga contra corta | Gana la larga | Puntos por mano a favor de la larga |
|---|---|---|
| IA con señas (12.000 vueltas contra 3.000) | **51%** (entre 49% y 53%) | +0,02 (entre −0,01 y +0,04) |
| IA sin señas (12.000 contra 3.000) | **51%** (entre 49% y 53%) | +0,03 (entre 0 y +0,05) |
| Bot de teoría de juegos (5 millones de repartos contra 1 millón) | **51%** (entre 49% y 53%) | +0,03 (entre +0,01 y +0,04) |
| IA de mano a mano (6.000 vueltas contra 1.500) | **55%** (entre 53% y 57%) | +0,07 (entre +0,05 y +0,08) |

En las tres primeras no se distingue de tirar una moneda: entrenar cuatro o cinco veces más no las hizo ganar más partidos, y a lo sumo sacan un punto más cada 30 a 50 manos. La única que mejora claro es la de mano a mano, que jugó diez veces más manos que su versión corta (31 millones contra 3). En la [tabla de posiciones](#la-tabla-de-posiciones-las-seis-ia-en-pareja-quedan-muy-parejas) pasa lo mismo: las largas quedan un poco arriba de las cortas, pero los márgenes se pisan. Una explicación probable es que con 3.000 vueltas las IA en pareja ya estaban cerca de lo mejor que puede aprender esta receta; no lo probamos. Lo que sí cambió es el idioma, porque la corrida larga se entrenó de cero.

### 7. Juegan a sacar puntos, no a ganar el partido

Al entrenar, el premio de cada mano son los puntos que sacó. Nadie le dice a la IA que el partido termina a 30, y eso se nota en los finales.

<p align="center"><img src="docs/img/probabilidad_de_ganar.png" alt="Mapa de colores de 30 por 30 casilleros: para cada marcador, con los puntos de tu pareja en el eje vertical y los del rival en el horizontal, la probabilidad de ganar el partido, de rojo (casi seguro que perdés) a azul (casi seguro que ganás), con curvas del 10%, 25%, 50%, 75% y 90%" width="640"></p>

**Cómo se lee.** Cada casillero es un marcador: tus puntos para arriba, los del rival para la derecha. El color dice cuántos partidos de cada 100 gana tu pareja desde ahí si las dos juegan como la IA con señas: azul, casi todos; rojo, casi ninguno; blanco, la mitad. Lo estimamos jugando 3.000 manos desde cada uno de los 900 marcadores; el error típico de cada casillero es de 0,14 puntos porcentuales en promedio, y 0,9 como mucho.

Con el rival en 29, cada punto propio pesa: yendo 25 se gana el 6,8% de los partidos; yendo 27, el 18,6%, y yendo 28, el 24,7%. Yendo 10, menos del 0,1%: ese partido ya está perdido de antemano. Para comprobar la tabla jugamos 5.000 partidos enteros desde 27 a 29, y la IA ganó el 18,4% (entre 17,4% y 19,5%).

**Qué hace la IA en esos finales.** Con el rival en 29, cualquier punto que le des termina el partido: no querer el truco o irse al mazo es perder en el acto. Querer nunca es peor, porque aunque la mano venga mala deja alguna chance. Pusimos a la IA con señas a jugar contra sí misma desde marcadores fijos, 20.000 manos y 5.000 partidos por marcador, y miramos qué contesta la primera vez que le cantan truco:

| Marcador de la pareja que mira | Gana el partido | No quiere el truco |
|---|---|---|
| 0 a 0 | la mitad | **45,9%** (entre 45,2% y 46,5%) |
| Va 10, el rival 29 | 0 de 5.000 (menos del 0,1%) | 44,3% (entre 43,2% y 45,4%) |
| Va 27, el rival 29 | 18,4% (entre 17,4% y 19,5%) | **42,9%** (entre 41,8% y 44,0%) |
| 29 a 29 | la mitad | 0,6% (entre 0,2% y 1,4%) |

Yendo 27 contra 29, la IA rechaza el truco casi tanto como a 0 a 0, y cada rechazo le regala el partido al rival. Yendo 10 contra 29 rechaza parecido, pero ahí no cambia nada. La IA con espías y la sin señas hacen lo mismo: yendo 27 contra 29 rechazan el truco el 41,9% (entre 40,8% y 42,9%) y el 48,2% (entre 47,1% y 49,3%) de las veces.

No es que ignore el marcador del todo. A 29 iguales casi nunca rechaza el truco, y el envido sí lo cuida: no lo quiere el 53,8% de las veces a 0 a 0 (entre 53,1% y 54,5%) y el 6,1% yendo 27 a 29 (entre 5,7% y 6,5%). Por qué distingue 29 a 29 y no 27 a 29, no lo sabemos: a 29 iguales casi no se canta truco (845 veces en 25.000 manos), así que son pocas situaciones y distintas de las de siempre.

Una explicación probable es el premio: en puntos, no querer un truco con una mano mala es buen negocio, porque perdés 1 en vez de arriesgar 2. En el partido, yendo 27 a 29, ese punto es el último.

**Probamos arreglarlo, y salió a medias.** Cambiamos el premio: en vez de los puntos de la mano, la IA cobra cuánto le subió o le bajó la probabilidad de ganar el partido, leída de la tabla de arriba. Sumado a lo largo de un partido, ese premio da "ganaste o perdiste" menos un número fijo, así que lo que conviene pasa a ser ganar el partido. Para que la comparación sea limpia, dos versiones arrancaron del mismo modelo largo y entrenaron 2.000 vueltas más: una con el premio nuevo y otra, el **control**, con el premio por puntos de siempre. Hicimos lo mismo con la IA de mano a mano, y repetimos todo con cinco semillas. Los números son el promedio de las cinco, y entre paréntesis va el intervalo del 95% según cuánto cambian de una semilla a otra.

| IA con señas | Premio por partido | Control por puntos |
|---|---|---|
| No quiere el truco yendo 27 a 29 | **27,8%** (entre 24,1% y 31,5%) | 43,8% (entre 43,1% y 44,6%) |
| Gana el partido desde 27 a 29, contra la original | 20,3% (entre 19,9% y 20,7%) | 18,1% (entre 17,4% y 18,8%) |
| Gana contra el jugador clásico | 72,6% (entre 69,7% y 75,5%) | 75,5% (entre 72,5% y 78,4%) |
| Una contra la otra | 49,5% (entre 48,5% y 50,4%) | el resto |

La conducta cambió como esperábamos en las cinco semillas, y **ayuda justo en el final, pero no alcanza para ganar más partidos enteros**. Desde 27 a 29, la del premio nuevo gana 2,1 puntos porcentuales más que su control (entre 1,2 y 3,1). Una contra la otra, en partidos completos, empatan. En mano a mano sí queda una ventaja chica: le gana a su control el 52,8% (entre 51,2% y 54,4%). Las cinco semillas parten del mismo modelo largo, así que miden el azar de estas 2.000 vueltas y no el de entrenar todo de cero. Las cuentas están en [TECNICO](TECNICO.md#recompensa-por-partido).

**En la demo lo arreglamos por otro lado.** Ahí ninguna red puede no querer un truco o un envido, ni irse al mazo, si con eso pierde el partido. Además, las redes aprendieron en partidos a 30 y en los de 15 leían mal cuánto faltaba: si faltaban 5 puntos, creían que faltaban 10. Ahora un partido a 15 lo ven como la segunda mitad de uno a 30. Y de mano a mano juega la versión del premio por partido. Con los tres cambios, a 15 le gana a la IA de mano a mano que estaba antes en la demo el **56,2%** de 8.000 partidos (entre 55,1% y 57,3%). Las mediciones del resto de esta página son de las redes sin esa regla.

## Por qué cada bot le gana al otro

Para explicar un resultado no alcanza con contar partidos ganados. La herramienta [`comparar.py`](scripts/comparar.py) juega 2.000 partidos duplicados entre dos bots y mide dos cosas:

- **De dónde sale cada punto.** En el truco hay cuatro formas de sumar: ganar el envido, ganar la mano jugando las cartas, que el rival no quiera tu truco, o que el rival se vaya al mazo. Se cuenta cuántos puntos por mano saca cada uno de cada lado.
- **Cómo juega cada uno.** Qué tan seguido canta envido o truco, cuántas veces miente (canta envido con menos de 25, o truco sin ninguna carta mejor que un dos), cuántas veces acepta cuando le cantan, y cuántas veces abandona la mano.

Cada experimento se jugó por separado, con sus propios repartos, así que el mismo enfrentamiento puede aparecer como 75,1%, 76,2% o 76,9% según la tabla: esa diferencia está dentro del margen de error.

### Contra el jugador clásico: lo aprietan y se achica

<p align="center"><img src="docs/img/fuentes_vs_clasico.png" alt="Puntos por mano que sacan la IA con señas, la IA sin señas y la IA con espías contra el jugador clásico, separados por envido, cartas, truco no querido y mazo" width="760"></p>

| Cómo juega | IA con señas | IA sin señas | Jugador clásico |
|---|---|---|---|
| Canta envido primero | 61% de las manos | 71% | 19% a 20% |
| …teniendo menos de 25 (mintiendo) | 43% de esas veces | 50% | 8% a 9% |
| Canta truco | 42% de las manos | 64% | 25% a 31% |
| Cuando le cantan truco, no quiere | 48% | 54% | **68% a 72%** |
| Cuando le cantan envido, no quiere | 52% | 52% | **76% a 77%** |
| Se va al mazo | 20% de las manos | 13% | 0% |

El clásico tiene un punto débil: **se achica**. Rechaza tres de cada cuatro envidos y siete de cada diez trucos, y las IA aprendieron a explotarlo. Cantan mucho, a veces sin nada, y se llevan los puntos del "no quiero": es el bloque más grande del gráfico. A cambio, cuando la mano viene mala, se van al mazo y pierden poco. El clásico nunca se va al mazo, y cuando acepta suele tener con qué: gana entre el 65% y el 72% de los envidos que se juegan. (En la columna del clásico hay dos números porque jugó dos mesas, una contra cada IA.)

### La IA sin señas le saca más puntos al clásico: aprieta más y no se confunde espiando

Con los mismos repartos, la IA sin señas le gana al clásico el **76,7%** (entre 74,8% y 78,5%) y la IA con señas, el **75,1%** (entre 73,2% y 77,0%). En partidos no se distinguen, porque los márgenes de error se pisan, pero la sin señas le saca más puntos por mano: +0,36 (entre 0,34 y 0,38) contra +0,30 (entre 0,28 y 0,32). Raro, si las señas valen tanto. La investigación tiene dos partes.

**La IA con señas se confunde un poco espiando al clásico.** El clásico hace las señas de siempre del truco, y cuando la IA las pesca las lee con su propio diccionario: es como escuchar otro idioma creyendo que es el tuyo. Lo probamos rompiendo una cosa por vez, otra vez con partidos duplicados:

| La IA con señas contra el clásico… | Gana |
|---|---|
| Normal | 76,2% |
| **Sin ver nunca las señas del clásico** | **78,8%** |
| Viendo ruido en vez de las señas del clásico | 78,2% |
| Con las señas de su compañero mezcladas | 56,4% |
| Haciendo siempre el mismo gesto | 47,1% |

Espiar al clásico le cuesta 2,6 partidos de cada 100 (entre −0,2 y 5,4): probablemente algo le cuesta, pero con 1.000 partidos no se distingue de cero. Sin espiar, llega a lo mismo que la IA sin señas. Y para ella las señas de su compañero son importantísimas: sin ellas cae casi a la mitad. Con la IA entrenada con espías pasa algo parecido: de 72,1% sube a 74,6% sin espiar.

**La IA sin señas aprieta más.** Como no sabe qué tiene su compañero, aprendió a presionar más: canta truco en el 64% de las manos, contra el 42% de la que tiene señas. Contra un rival que se achica, eso rinde: saca +0,34 puntos por mano con el truco que el clásico no quiere, contra +0,26.

### Cara a cara: casi un empate, y la diferencia está en el envido

Entre ellas, en partidos, es casi un empate: la de señas gana el **51,8%** (entre 49,6% y 53,9%). En puntos le saca una ventaja chica, +0,03 por mano (entre +0,01 y +0,05). Con el envido gana +0,07 por mano: canta envido primero la mitad de seguido que la otra (23% de las manos contra 51%), miente menos (32% de esas veces contra 47%), y de los envidos que se juegan gana el 65%. Una explicación probable es que sus señas de envido (las cejas del pie, el beso del segundo) le dicen cuándo conviene. Pero casi todo eso lo devuelve yéndose al mazo, que hace casi el doble de seguido (23% de las manos contra 12%) y le cuesta 0,08 por mano.

### El clásico también juega mejor con señas

El clásico con sus señas le gana a su versión muda el **67,7%** de las veces (entre 65,6% y 69,7%), y toda la diferencia sale del truco. Como su compañero le avisa cuando tiene un ancho o un siete bravo, canta truco más seguido (47% de las manos contra 33% de la versión muda), y el clásico mudo, que no sabe nada, rechaza el 82% de los trucos que le cantan.

### Mano a mano: la red neuronal le gana al bot de teoría de juegos, por poco

Para el truco de a dos hay dos bots que aprendieron solos, cada uno a su manera:

- **La IA de mano a mano** es una red neuronal como las de pareja, pero entrenada de a dos: jugó 31 millones de manos contra copias de sí misma.
- **El bot de teoría de juegos** no es una red, sino una tabla armada con el mismo método que usan los bots de póker (ver MCCFR en el glosario), con cinco millones de repartos. Para que la tabla entre en memoria agrupa situaciones parecidas: para él, 27 y 28 de envido son lo mismo, y el marcador lo ve en solo dos tramos.

<p align="center"><img src="docs/img/fuentes_mano_a_mano.png" alt="Barras de puntos por mano a favor de la IA de mano a mano y del bot de teoría de juegos contra el jugador clásico, separados en envido, cartas, truco no querido, mazo y total" width="720"></p>

| Mano a mano contra el clásico | IA de mano a mano | Bot de teoría de juegos |
|---|---|---|
| **Gana** | **83%** (entre 82% y 85%) | **76%** (entre 75% y 78%) |
| Puntos de ventaja por mano | +0,33 | +0,24 |
| De esos, por el envido | **+0,21** | +0,16 |
| …y por jugar las cartas | **+0,20** | +0,16 |
| Canta envido primero | 58% de las manos | 53% |
| …con menos de 25 (miente) | 45% de esas veces | 43% |
| El clásico no quiere el envido | 81% | 81% |
| Se va al mazo | 23% de las manos | 23% |

Los dos usan la misma receta que las IA en pareja: cantan mucho, mienten seguido y se van al mazo cuando la mano viene mala. Con el truco que el clásico no quiere sacan lo mismo. **La diferencia está en el envido y en jugar las cartas**, que a la red le rinden más. Una explicación probable es que la red ve las cartas y el marcador exactos, y la tabla los ve agrupados.

Cara a cara, la red le gana a la tabla el **54%** de las veces (entre 52% y 56%), una ventaja chica. Saca más jugando las cartas y un poco más con el envido, pero la tabla le arranca más trucos: la red no quiere el 48% de los trucos que le cantan, y la tabla, el 40%.

### La tabla de posiciones: las seis IA en pareja quedan muy parejas

<p align="center"><img src="docs/img/liga.png" alt="Ranking Elo de la liga en pareja: las tres IA de la corrida larga, sus versiones cortas, el jugador clásico, el clásico sin señas y el jugador al azar, cada uno con su margen de error" width="640"></p>

Hicimos una liga: seis IA en pareja (las tres de la corrida larga y sus versiones cortas) jugaron 400 partidos contra cada una de las otras, contra el clásico, el clásico sin señas y el jugador al azar. El puntaje es un **Elo**, como en el ajedrez: 200 puntos de diferencia es ganar unas 3 de cada 4 partidas. Con el clásico en 0, las seis IA quedan entre +139 y +177: las tres largas entre +157 y +177, un poco arriba de sus versiones cortas (+139 a +154), aunque los márgenes se pisan. El clásico sin señas queda en −84 (entre −101 y −67) y el jugador al azar, en −323 (entre −350 y −302). En la liga de mano a mano, la IA de mano a mano queda en +188 (entre +161 y +218) y el bot de teoría de juegos, en +152 (entre +124 y +180).

## Tres experimentos más

**¿Cuánto se le puede sacar a cada IA?** Entrenamos una red nueva contra cada bot congelado, con el único objetivo de ganarle a ese. Todas encontraron por dónde: le ganan a la IA con señas el **64,2%** de los partidos (entre 62,1% y 66,3%), a la IA con espías el 65,5%, a la IA sin señas el **74,9%**, a la de mano a mano el 71,5%, al bot de teoría de juegos el 66,2% y al jugador clásico el 97,2%. O sea que nuestras IA juegan bien, pero están lejos de ser imbatibles. Son pisos: un rival entrenado por más tiempo podría sacarles más.

<p align="center"><img src="docs/img/explotabilidad.png" alt="A la izquierda, cuántos partidos gana cada red entrenada solo para ganarle a un rival, a medida que entrena. A la derecha, dónde terminó: 64,2% contra la IA con señas, 65,5% contra la IA con espías, 74,9% contra la IA sin señas, 71,5% contra la de mano a mano, 66,2% contra el bot de teoría de juegos y 97,2% contra el jugador clásico" width="860"></p>

**¿Se callan de a poco o de golpe cuando los espían?** Entrenamos 18 equipos más chicos, tres por cada nivel de espionaje entre 0% y 75%. Lo que dicen sobre el envido baja de a poco, de 0,30 bits sin espías a 0,01 cuando les pescan el 75% de los gestos. Lo que dicen sobre la mejor carta también termina casi en cero (0,02), pero en el medio cada equipo salió muy distinto, y con tres por nivel no se puede dibujar la curva con precisión.

<p align="center"><img src="docs/img/barrido_espias.png" alt="Información que pasa la seña según la probabilidad de que los rivales vean cada gesto: la del envido baja de 0,30 bits a 0,01; la de la mejor carta va de 0,22 a 0,02, con un pico de 0,39 en 10% y mucha diferencia entre semillas" width="640"></p>

**¿Cuánto vale que sea una conversación?** Diez equipos hicieron las señas todos a la vez, sin ver la del compañero hasta el final, y otros diez hablaron en orden. La seña dejó de depender de la del compañero, como tenía que pasar. Contra el clásico, los que conversan ganan el 71,2% (entre 68,8% y 73,7%) y los otros el 68,6% (entre 66,3% y 71,0%). Son 2,6 puntos porcentuales a favor de conversar, pero con diez equipos de cada tipo esa diferencia todavía puede ser azar.

Los detalles están en [TECNICO](TECNICO.md#señas-simultáneas-barrido-de-espías-y-explotabilidad).

## Cómo se juega la demo

La demo juega con los modelos de las corridas largas, los mismos de las mediciones de arriba, salvo de mano a mano: ahí juega la versión que siguió entrenando con el premio por partido (ver [conclusión 7](#7-juegan-a-sacar-puntos-no-a-ganar-el-partido)), que le gana al clásico 87 de cada 100.

1. Entrá a **[francataldi.github.io/truco-senas](https://francataldi.github.io/truco-senas/)** y esperá unos segundos: el navegador baja Python y los modelos.
2. Elegí **En parejas** o **Mano a mano**, y **Jugar** o **Mirar**. Debajo de cada jugador hay un párrafo que explica qué tiene de distinto y cuántos partidos de cada 100 le gana al clásico. Ese número sale de otra tanda de 2.000 partidos duplicados, así que puede diferir en uno o dos puntos de las tablas de arriba; el de la IA sin señas se midió en una mesa donde nadie hace señas, y por eso da 87 en vez de 77. También podés elegir si se juega a 15 o a 30, qué tan seguido los rivales pescan tu seña y si querés jugar con las cartas abiertas.
3. **En parejas** jugás con la IA con señas de compañera contra dos rivales. Antes de cada mano elegís un gesto: cada botón dice qué va a entender tu compañero si lo hacés desde tu lugar en la ronda, y el que haría la IA en tu lugar viene marcado como **sugerida**. Cuando tu compañero hace el suyo, la demo te dice qué quiso decir, leído con el diccionario del lugar desde donde lo hizo.
4. **El panel del idioma**, a la derecha, muestra el diccionario de tu compañero: qué anuncia cada gesto, qué tan seguido es cierto y qué tan seguido lo usa. Arriba tiene un selector con los cuatro lugares de la ronda, **Mano, Segundo, Tercero y Pie**. Tu lugar en esta mano viene elegido y destacado con la palabra "vos", y el de tu compañero dice "compañero". Tocando otro lugar ves cómo cambian de sentido los mismos gestos (es la [conclusión 1](#1-se-inventaron-un-idioma-y-es-una-conversación-cada-lugar-de-la-ronda-tiene-su-propio-diccionario)), y un link te muestra el promedio de los cuatro. Cada gesto se nombra con el mismo criterio que la tabla de la conclusión 1, más algunos enunciados que hacen falta para leer las señas del clásico, como "ancho de espada". El diccionario de cada lugar no tiene en cuenta la seña del compañero, así que para el tercero y el pie muestra el sentido más común: por ejemplo, si el mano avisó ancho o siete bravo, la boca a la derecha del tercero ya no anuncia nada, aunque el panel diga "a lo sumo un dos". La pestaña **Rivales** muestra el idioma de los rivales.
5. **Mano a mano** jugás vos solo contra el bot que elijas. Viene elegida la IA de mano a mano, la red neuronal, que es la que más le gana al clásico, pero también podés jugar contra el bot de teoría de juegos, el clásico o el jugador al azar. No hay señas, porque no hay compañero.
6. **Qué piensa la IA** muestra qué haría en tu lugar alguien que habla el idioma de tu compañero (mano a mano, tu propio rival), qué tan segura está de cada jugada, cuántos puntos espera sacar en la mano y, en pareja, qué cree que tiene tu compañero. Lo que pensaban los demás se muestra al terminar la mano, para no mostrarte sus cartas antes de tiempo. Ahí también ves las cartas de todos y si cada seña cumplió lo que anunciaba.
7. **Mirar** es ver jugar solos a los bots, a la velocidad que quieras.

<details>
<summary><b>¿No sabés jugar al truco? Las reglas en 1 minuto</b></summary>

- Se juega con baraja española sin 8, 9 ni comodines, en parejas o de a dos, a 30 puntos.
- Cada uno recibe 3 cartas y se juegan 3 bazas: gana la mano quien gana 2.
- Las cartas no valen por número sino por jerarquía. De mayor a menor: ancho de espada y ancho de basto (los **anchos**), 7 de espada y 7 de oro (los **sietes bravos**), los tres, los dos, los anchos falsos, los doce, onces y diez, los sietes falsos, seis, cinco y cuatro.
- **Truco:** se canta para que la mano valga más (truco 2, retruco 3, vale cuatro 4). El rival acepta con "quiero" o no quiere y le regala los puntos.
- **Envido:** antes de la primera baza se apuesta a quién tiene más puntos, sumando dos cartas del mismo palo más 20.
- **Irse al mazo:** abandonar la mano y regalarle al rival lo que valía hasta ese momento.
- **Señas:** en pareja, cada jugador hace una antes de la mano, en el mismo orden en que se juega. Los rivales a veces la ven, como en una mesa de verdad.
- **Simplificaciones:** solo responde el rival que sigue al que canta; irse al mazo en la primera baza da 1 punto aunque no se haya cantado envido; en pareja, si uno se va al mazo se termina la mano para los dos, cuando en el truco de verdad el compañero puede seguir jugando; la falta envido vale lo que le falta para ganar al que va adelante; se juega sin flor.

</details>

<p align="center"><img src="docs/img/demo.jpg" alt="La demo en la computadora: el marcador y lo que piensa la IA a la izquierda, la mesa con las cartas en el centro y las señas de la mano con el diccionario de tu compañero a la derecha" width="600"> <img src="docs/img/demo_celu.jpg" alt="La demo en el celular: la mesa arriba y abajo los ocho gestos para elegir la seña, con la sugerida marcada" width="190"></p>

## Glosario de machine learning, en castellano

| Término | Qué es, en criollo | En este proyecto |
|---|---|---|
| **Inteligencia artificial (IA)** | Un programa que hace algo que parece requerir inteligencia, como jugar bien a las cartas. | Los jugadores que aprendieron solos. |
| **Machine learning** o aprendizaje automático | Hacer que un programa aprenda de la experiencia en vez de escribirle las reglas a mano. | Las IA aprendieron jugando; nadie les programó cuándo cantar. |
| **Red neuronal** | Una fórmula enorme con muchas perillas ajustables. Entra información y sale una decisión. | Unas 900.000 perillas. Entra lo que ve el jugador, sale qué tan conveniente es cada jugada. |
| **Parámetros** o pesos | Las perillas de la red. Aprender es encontrar dónde ponerlas. | Arrancan al azar y se ajustan después de cada tanda de manos. |
| **Entrenamiento** | El proceso de ajustar las perillas mirando resultados. | Unas cinco horas de cálculo y 61 millones de manos para la pareja principal. |
| **Corrida** | Un entrenamiento completo, de principio a fin, con su configuración. | La corrida corta (3.000 vueltas) y la larga (12.000), cada una entrenada de cero. |
| **Aprendizaje por refuerzo** | Aprender por prueba y error: probás, ves si te fue bien y repetís lo que funcionó. Como entrenar a un perro con premios. | El premio son los puntos ganados en cada mano. |
| **Recompensa** o premio | El número que le dice al programa si lo hizo bien. | La diferencia de puntos entre las dos parejas al terminar la mano. En el experimento de la conclusión 7 es cuánto subió o bajó la probabilidad de ganar el partido. |
| **Probabilidad de ganar el partido** | De cada 100 partidos que arrancan en un marcador dado, cuántos gana cada uno. En el backgammon le dicen *equity*. | La figura de la conclusión 7, estimada jugando 3.000 manos desde cada marcador. |
| **Política** | La forma de decidir: para cada situación, qué tan probable es que elija cada jugada. | Lo que muestra "Qué piensa la IA": "62% envido, 20% no quiero…". |
| **Self-play** | Aprender jugando contra copias de uno mismo, sin partidas de personas. | Los cuatro asientos son la misma red. A veces juega contra versiones viejas suyas, para no olvidarse cómo ganarles. |
| **PPO** | El método de aprendizaje por refuerzo que usamos. Corrige de a poco, sin dar volantazos que arruinen lo aprendido. | Es el que movió las perillas. |
| **Iteración** o vuelta | Una vuelta del ciclo: jugar una tanda de manos y ajustar las perillas una vez. | Unas 5.000 manos cada una; la pareja principal hizo 12.000. |
| **Exploración** | Probar cosas nuevas aunque no parezcan las mejores, para descubrir si sirven. | Al principio elige casi al azar; con el tiempo, cada vez más lo que sabe que conviene. |
| **Comunicación emergente** | Que unos agentes inventen un idioma solos porque les sirve para la tarea. | Las señas que se inventaron las IA. |
| **Mano, segundo, tercero y pie** | El orden en que juegan los cuatro de una mesa: el mano empieza y el pie es el último. El mano y el tercero son compañeros; el segundo y el pie, también. | Las señas se hacen en ese orden, y cada lugar tiene su propio diccionario. |
| **Diccionario** | Qué quiere decir cada palabra. | Qué anuncia cada gesto, y qué tan seguido es cierto, según quién lo hace. |
| **Clave** o contraseña | Un dato que comparten dos y sin el cual un mensaje no se entiende. | La moneda que tira el segundo de la pareja con espías: sin ella, el gesto del pie dice la mitad. |
| **Bits** | Una medida de información. Un bit es lo que te dice la respuesta a una pregunta de sí o no con 50% y 50%. | Su seña dice 0,57 bits sobre su mejor carta: algo más que media pregunta de sí o no. |
| **Información mutua** | Cuánto te ayuda saber una cosa para adivinar otra. Si es cero, no ayuda nada. | Cuánto ayuda la seña para adivinar las cartas. Es la medida en bits de arriba. |
| **Acierto** | Qué tan seguido adivinás bien. | Adivinando la mejor carta del compañero, 22% sin seña y 38% con la seña de la IA, sabiendo quién la hizo. |
| **Ablación** | Sacarle o romperle una parte a un sistema para medir cuánto aportaba. | Mezclar las señas, ocultarlas o hacer siempre el mismo gesto. |
| **Control** | Una versión igual en todo menos en lo que querés probar, para comparar. | Las parejas entrenadas sin ayudas, para ver si el idioma salía de ahí, y la que sigue con el premio por puntos en el experimento de los finales. |
| **Semilla** | El número que fija el azar de un experimento. Distinta semilla, distinta tirada de dados. | Cinco parejas iguales con semillas distintas inventaron cinco idiomas distintos. |
| **Cross-play** | Juntar agentes que aprendieron por separado para ver si se entienden. | Compañeros de parejas distintas: no se entienden. |
| **Explotabilidad** | Cuánto le puede sacar a un jugador el mejor rival posible, entrenado especialmente para ganarle. | A la IA con señas le ganan el 64,2% de los partidos; a la IA sin señas, el 74,9%. |
| **Tasa de victoria** | De cada 100 partidos, cuántos gana. | La medida principal de todo el proyecto. |
| **Margen de error** o intervalo de confianza del 95% | El rango donde está casi seguro el valor real, porque jugamos una cantidad finita de partidos. Con más partidos, el rango se achica. | "76,9% (entre 75,0% y 78,7%)". |
| **Intervalo de Wilson** | Una forma de calcular el margen de error de un porcentaje que anda bien aunque esté cerca de 0% o de 100%. | Los finales de partido: "0,6% (entre 0,2% y 1,4%)". |
| **Bootstrap** | Una forma de calcular el margen de error: rehacer la cuenta miles de veces sorteando partidos de los que ya se jugaron. | Lo usamos para casi todos los márgenes de error. |
| **Partidos duplicados** | Jugar cada reparto dos veces cambiando de lugar a los jugadores, para que la suerte de las cartas se cancele. Se usa en el bridge de torneo. | Con esto los resultados se volvieron mucho más precisos. |
| **Elo** | El puntaje del ajedrez: la diferencia entre dos jugadores predice cuánto gana cada uno. | La tabla de posiciones de la liga. |
| **Heurístico** o jugador clásico | Un jugador programado a mano con reglas fijas, sin aprendizaje. | La vara contra la que se miden las IA. |
| **Teoría de juegos** | La matemática de las decisiones cuando el resultado depende de lo que hace el otro. | El bot del mano a mano. |
| **Equilibrio** | Una forma de jugar a la que nadie le puede sacar ventaja cambiando la suya, como el piedra, papel o tijera jugado al azar. | Lo que busca el bot de teoría de juegos. |
| **MCCFR** | Un método de teoría de juegos: el bot juega contra sí mismo, anota cuánto se arrepiente de no haber elegido otra jugada en cada situación, y va eligiendo más seguido lo que menos arrepentimiento le deja. Es la base de los bots de póker. | El bot de teoría de juegos jugó cinco millones de repartos así. |
| **Abstracción** | Agrupar situaciones parecidas para que entren en memoria. | El bot de teoría de juegos trata igual "tengo 27 de envido" y "tengo 28". |
| **Bonus de información** | Un premio chiquito por hacer señas que dependan de la mano, sin decir de qué. | Una de las dos ayudas. El control mostró que no hacía falta. |
| **Cabeza auxiliar** | Una tarea extra que se le da a la red para que aprenda algo útil. | Adivinar las cartas del compañero. Es lo que muestra la demo en "Qué puede tener tu compañero". |
| **Pyodide** | Python funcionando adentro del navegador. | Gracias a eso la demo no necesita servidor. |

## Para quien programa

Cómo está hecho, cómo correrlo, qué hay en cada carpeta y las referencias están en **[TECNICO.md](TECNICO.md)**.

El código se puede usar libremente bajo la [licencia MIT](LICENSE).

<div align="center"><sub>Hecho por <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · también hice <a href="https://github.com/francataldi/clima-ensambles">un pronóstico del clima global por ensambles</a></sub></div>
