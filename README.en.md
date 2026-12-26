<div align="center">

<sub>[Versión en castellano](README.md)</sub>

# 🃏 Truco with signals

**AI agents taught themselves to play truco, the Argentine partnership card game. Nobody told them what any signal means, and they invented their own language.**

[![tests](https://github.com/francataldi/truco-senas/actions/workflows/tests.yml/badge.svg)](https://github.com/francataldi/truco-senas/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![pytorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![hands](https://img.shields.io/badge/hands%20played-61.4%20million-b5352c)

### [▶ Play in your browser](https://francataldi.github.io/truco-senas/)

<a href="https://francataldi.github.io/truco-senas/"><img src="docs/img/demo.gif" alt="Demo animation: a truco hand is dealt, the language panel shows what each gesture means depending on the seat in the signaling round, the player makes the signal the AI suggests, the partner answers with another one, the first cards are played and the hand ends with two points for the player's team" width="900"></a>

<sub>Nothing to install. Play with an AI partner against two opponents, or heads-up against the bot of your choice, and watch what the AI is thinking as you play.</sub>

</div>

---

The demo and the text inside the figures are in Spanish; the captions below explain what each figure shows.

## In 30 seconds

- Four artificial players played **61 million hands** of truco against each other. At first they played at random; by the end they beat a hand-coded player built on the rules of someone who knows the game in **3 out of 4 matches**.
- Before each hand they could make one of **8 meaningless gestures** to their partner, and they invented **a language that works as a conversation**: the same gesture means different things depending on who makes it. "Mouth to the left" means "I hold an ancho or a siete bravo" (the four top cards) for the first three players, and it is true **100% of the time**; for the last one it means "my best card is a three" (97%).
- When opponents could spy on the signals, **two of the four players went silent and the last one learned to speak in code**: its gesture only makes sense if you also saw its partner's.
- They beat the rule-based player mostly by **pressuring it**: they call often, sometimes bluffing, and it folds. Heads-up, another neural network beats it in **83 out of 100 matches**.
- Training them **four times longer barely changed anything**: the long version beats the short one 51% of the time, a coin flip.
- **They play for points, not to win the match.** Trailing 27 to 29, declining a truco loses the match on the spot, and the AI still declines it **43 times out of 100**, almost as often as at 0–0. We tried rewarding it for winning the match instead of for points: it declines much less (28 out of 100, averaged over five seeds) but does not win more full matches.

## If you have never heard of reinforcement learning

An ordinary program follows rules someone wrote: "if you have 27 or more envido points, call envido". Here there are no rules. The program **learns by trying**, like someone teaching themselves truco by playing thousands of games and keeping whatever made them win.

Each player is a **neural network**: a huge formula with about 900,000 knobs that turns what the player sees (its cards, what has been played, the score, the signals) into a decision (which card to play, whether to call, whether to accept). At first the knobs are set at random and it plays at random. After each batch of hands, every knob moves a little in the direction that would have earned more points.

```mermaid
flowchart LR
    A["Plays thousands of hands<br/>against copies of itself"] --> B["Looks at how many points<br/>each decision won or lost"]
    B --> C["Nudges its knobs<br/>to repeat what worked"]
    C --> A
```

That loop ran 12,000 times, about 61 million hands, in about five hours of compute. This is **reinforcement learning**: nobody shows the program how to play; it is only told how many points it scored in each hand. That detail matters: the reward is the points of the hand, not winning the match, and [finding 7](#7-they-play-for-points-not-to-win-the-match) shows what follows from it.

Technical terms used below are explained in the [glossary](#glossary).

## The signals

In real truco, partners signal each other secretly: raising the eyebrows means the ace of swords, a wink means the ace of clubs. If an opponent catches the signal, they take advantage.

Here, before each hand, each player picks one of 8 gestures: eyebrows, wink, mouth to the right, mouth to the left, bitten lip, tongue out, eyes closed and kiss. **None of them means anything in advance.** The agents only want to win points; if the gestures help with that, they have to give them a meaning.

```mermaid
flowchart LR
    V["A player makes a gesture"] --> C["The partner<br/>always sees it"]
    V -. "1 time in 5" .-> R["The opponents<br/>catch it"]
```

There were four questions:

1. Do they invent a language, or do the gestures stay noise?
2. If they do, what does each signal mean?
3. What happens to the language when opponents spy?
4. Does the language come from the game, or from the small nudges we gave them during training?

Everything below comes from the **long run**, the signaling AI trained for 12,000 iterations, which is the one playing in the demo. Where an experiment was only done with the **short run** (3,000 iterations), it says so. Ranges in parentheses, like (47.1% to 53.3%), are 95% confidence intervals.

## What we found

### 1. They invented a language, and it is a conversation: each seat in the round has its own dictionary

Signals are made in order, starting with the *mano* (the first player), and each player sees their partner's signal as soon as it is made. So the third and fourth players speak **after** seeing what their partner said:

```mermaid
flowchart LR
    M["1st mano<br/>team A"] --> S["2nd segundo<br/>team B"] --> T["3rd tercero<br/>team A"] --> P["4th pie<br/>team B"]
    M -. "the tercero already saw<br/>the mano's signal" .-> T
    S -. "the pie already saw<br/>the segundo's signal" .-> P
```

<p align="center"><img src="docs/img/posiciones_parejas_senas.png" alt="Heatmap for the signaling AI: for each of the 8 gestures and each seat in the round (mano, segundo, tercero and pie), what the gesture announces, how often it is true and how often it is used" width="900"></p>

Looking at 20,000 hands at the start of a match (80,000 signals), each seat uses its own gestures, and **the same gesture means something else depending on who makes it**. In parentheses, how often the claim is true; a dash means that seat does not use the gesture:

| Gesture | 1st mano | 2nd segundo | 3rd tercero | 4th pie |
|---|---|---|---|---|
| Mouth to the left | **ancho or siete bravo** (100%) | **ancho or siete bravo** (100%) | **ancho or siete bravo** (100%) | **best card is a three** (97%) |
| Eyebrows | — | — | best card is a three (50%) | **27+ envido** (99%) |
| Kiss | a siete bravo (56%) | **30+ envido** (97%) | — | — |
| Wink | no ancho, no siete bravo (88%) | no ancho, no siete bravo (92%) | — | — |
| Eyes closed | — | no ancho, no siete bravo (93%) | — | a two at best (90%) |
| Mouth to the right | — | — | a two at best (89%) | — |
| Bitten lip | — | — | — | ancho or siete bravo (63%) |
| Tongue out | — | ancho or siete bravo (53%) | — | — |

For reference, without looking at any signal: 28% of hands hold an ancho or a siete bravo, in 22% the best card is a three, in half (50%) it is a two or worse, and 25% have 27 or more envido points. Each seat also has a "nothing to report" gesture it uses most of the time: the mano winks (77% of its signals), the segundo closes its eyes (59%), the tercero turns its mouth to the right (48%).

**How much does a signal help?** Say you have to guess your partner's best card among 7 categories (an ancho, a siete bravo, a three, a two, and so on). Without any signal, the best you can do is always say "a three", and you are right **22%** of the time. Seeing the signal and knowing who made it, you are right **38%** of the time on average: 36% with the mano's signal, 31% with the segundo's, and 43% with the tercero's or the pie's, who speak most clearly. In information terms that is 0.57 bits of mutual information per signal, conditioned on the seat. Pooling the four seats as if they shared one dictionary gives 0.43 bits and 34% accuracy: information is lost because different meanings get mixed.

**Whoever speaks later listens first.** If the mano already announced an ancho or a siete bravo with "mouth to the left", the tercero almost always answers "mouth to the right" (92%), which in that case says nothing about its cards, and uses the eyebrows only to announce 30+ envido (94%). If the mano announced nothing, the tercero's "mouth to the right" means "a two at best" (100%) and the eyebrows mean "a three" (half the time). So the tercero's signal tells more to its partner, who knows its own signal, than to an opponent who catches it alone: 0.79 bits versus 0.66.

Nobody taught them the human convention, and they reached something similar: one signal for the top cards, one for the three and one for high envido, as at a real table. Announcing a weak hand also helps the partner. What a real table does not have is meaning that depends on the seat: they came up with that themselves. **To read a signal correctly you need to know who made it.**

**The score barely changes the language.** The AI also sees the score. At 15–15, each of the tercero's and the pie's gestures means the same as at 0–0, and "mouth to the left = ancho or siete bravo" holds for the first three seats. The mano and the segundo change words: the mano's kiss stops announcing a siete bravo and becomes another way to say "nothing" (it makes it 43% of the time), and the segundo switches its "nothing" gesture from eyes closed to tongue out. At 15–15 a signal says a bit less, 0.51 bits per signal versus 0.57, but most of that drop comes from the pie: it uses its vaguest gesture, the bitten lip, more often (54% of its signals versus 36%), and there it announces "ancho or siete bravo" less than half the time, so its signal drops from 0.71 to 0.54 bits.

### 2. Signals win matches

To find out how much something is worth, we take it away and measure the drop: an **ablation**. We played the AI against an exact copy of itself, which should win half the time, and broke something in one of the two. Each condition was played over 1,000 matches, and **each deal was played twice with the teams swapping seats** (duplicate matches), so the cards favor no one.

<p align="center"><img src="docs/img/ablaciones.png" alt="Bar chart with confidence intervals: how many extra matches out of 100 the signaling AI and the AI trained with spies lose if the partner's signals are shuffled, if it always makes the same gesture, if all signals are shuffled, if it does not spy, or if it sees the opponents' signals swapped" width="760"></p>

Untouched, it wins **50.2%** (47.1% to 53.3%), as it should. This is what happens when we break something in the signaling AI (blue bars; the orange ones are the team trained with spies from finding 4):

| What we took away | Extra matches lost out of 100 |
|---|---|
| Understanding the partner: its signals arrive shuffled at random | **17** (14 to 20) |
| Signaling: it always makes the same gesture | **18** (15 to 21) |
| All signals, own and spied | **22** (20 to 25) |
| Spying: it never sees the opponents' signals | 4 (0 to 7) |
| Trusting what it spies: it sees the opponents' signals, but swapped | **6** (3 to 9) |

Signals are worth a lot. Spying adds little, at the edge of what can be told apart from zero; the curious part is that the AI does trust what it spies, and if we swap it, it loses.

### 3. Each team invents its own language

<p align="center"><img src="docs/img/crossplay_crossplay.png" alt="Dot plot with confidence intervals: win rate against the rule-based player of the 5 short-run teams with their usual partner, with a partner from another team, and with the partner's signals shuffled at random" width="760"></p>

*This experiment was done with the short run and not repeated with the long one.* We trained 5 teams separately, 800 iterations each, each with its own random seed. With their usual partner, each beats the rule-based player **70%** of the time (68% to 72%). Pairing partners from different teams (cross-play) drops it to **57%** (55% to 59%), close to playing with the partner's signals shuffled at random (60%, 58% to 63%). The dictionaries of two teams agree 18% of the time, where chance would give 20%; but after relabeling the gestures to match as well as possible, they agree 55%, versus the 35% chance would give with the same relabeling: they invented similar ideas with different words. That is how languages work: the word is arbitrary, what matters is that both sides read it the same way.

The long run confirms it independently: trained from scratch, it chose different words. For the top cards it uses "mouth to the left"; the short run used "mouth to the right" for the ancho.

### 4. With spies, two go silent, one speaks plainly and the pie speaks in code

<p align="center"><img src="docs/img/posiciones_parejas_espias.png" alt="Heatmap for the team trained with spies: the mano always makes the same gesture, the segundo alternates two gestures that say nothing, the tercero uses two gestures that announce its best card, and the pie uses three gestures whose meaning depends on the segundo's signal" width="900"></p>

We trained another team against opponents who catch half the gestures instead of one in five. An earlier version of this README said that with spies "they go silent": that came from the short run of this team, which said almost nothing about its best card. With the long training it did not go silent: it changed how it talks, and **each seat did something different**.

- **The mano goes fully silent**: it always sticks its tongue out.
- **The segundo flips a coin**: it makes "mouth to the left" or "eyes closed", half and half, unrelated to its cards or its envido.
- **The tercero speaks plainly**: "mouth to the left" means "a two at best" (100%) and "bitten lip" means "a three or better" (87%). With its signal, guessing its best card goes from 22% to 38%, almost as much as with the signaling AI's tercero (43%).
- **The pie speaks in code**: its gesture depends on the coin its partner, the segundo, flipped.

| If the segundo made… | the pie makes… | and it means |
|---|---|---|
| mouth to the left (half the time) | bitten lip (85%) | nothing: its default gesture |
| | eyebrows (15%) | weak hand: a two at best (89%) |
| eyes closed (the other half) | eyes closed (82%) | under 27 envido (90%) |
| | bitten lip (15%) | **27+ envido (99.8%)** |
| | eyebrows (3%) | 30+ envido (71%) |

The same gesture, "bitten lip", says nothing or says "I have 27+ envido" depending on what the segundo did before. The segundo knows, because it is its own signal; an opponent who only catches the pie's gesture does not. In bits, what the pie's gesture says about its envido is worth 0.28 to its partner and 0.13 to an opponent who sees it alone: more than half the message stays hidden. An opponent who caught both signals (which happens one time in four) understands as much as the partner. It works like a password, with the segundo's coin as the key. Nobody asked for this; a likely explanation is that it hides the envido from the spies.

**Does it help them?** If this team's partner signals are shuffled, it loses 10 extra matches out of 100 (7 to 13; the orange bars in finding 2). To see where that loss comes from we played 1,000 duplicate matches against an intact copy, and compared with the same test on the signaling AI:

| Without understanding the partner, it loses per hand… | Team with spies | Signaling AI |
|---|---|---|
| in total | 0.16 points (0.12 to 0.19) | 0.21 points (0.19 to 0.24) |
| on envido | **0.07** (0.04 to 0.11) | 0.04 (0.02 to 0.06) |
| by folding too often | 0.03 | **0.12** |

For the team with spies, almost half the loss is envido: with shuffled signals it still calls envido just as often, but accepts more (35% of the envidos called against it, versus 31%), and wins 44% of the envidos played, where untouched it wins half. For the signaling AI, by contrast, only a fifth is envido, and most of the loss comes from folding too often.

The odd part is that **always making the same gesture costs them nothing**: they even win 3 extra matches out of 100 (0 to 6). A likely explanation is that with shuffled signals the partner believes false messages and plays badly, while with a fixed gesture it simply learns nothing, just like the spies. Why they did not then learn to go fully silent, we do not know.

Pooling the four seats as if they were one, the signal carries 0.11 bits about the best card (the short run carried 0.02): what the tercero says is drowned out by the silence of the other two. Per seat, it is 0.21.

### 5. The nudges did not create the language

During training we gave them two small nudges to speak and listen: a reward for making signals that depend on the hand (the **information bonus**, a positive-signaling bias) and an extra task of predicting the partner's cards (the **auxiliary head**). What if the language came from there and not from the game? To find out we trained three more teams, identical in everything, removing one nudge, the other, or both. These are **controls**.

<p align="center"><img src="docs/img/diccionario_parejas_sin_sesgos.png" alt="Heatmap for the short-run team trained without either nudge: for each of the 8 gestures, how often each hand feature (the anchos, the sietes bravos, any three, high envido) appears compared with the baseline; red is more often, blue less" width="760"></p>

*These controls come from the short run (3,000 iterations), so they are compared with the short version of the main team; they were not repeated with long training.*

| Team (short run) | Best-card guess with its signal | Understanding the partner is worth |
|---|---|---|
| Both nudges (the main one) | 41% | 16 matches out of 100 |
| No information bonus | 37% | 14 |
| No auxiliary head | 27% | 14 |
| Neither (the dictionary above) | 37% | 13 |

Without the signal the guess is right 22% of the time. **All four invented a language and use it**, so the language comes from the game. The differences between them cannot be attributed to the nudges: there is a single team of each kind, and teams that differ only in their seed already differ this much.

### 6. Training four times longer barely changes anything

The long run repeats the short one with four times the iterations. We played each long version against its short version over 2,000 duplicate matches:

| Long vs. short | Long wins | Points per hand for the long one |
|---|---|---|
| Signaling AI (12,000 iterations vs. 3,000) | **51%** (49% to 53%) | +0.02 (−0.01 to +0.04) |
| No-signal AI (12,000 vs. 3,000) | **51%** (49% to 53%) | +0.03 (0 to +0.05) |
| Game-theory bot (5 million deals vs. 1 million) | **51%** (49% to 53%) | +0.03 (+0.01 to +0.04) |
| Heads-up AI (6,000 iterations vs. 1,500) | **55%** (53% to 57%) | +0.07 (+0.05 to +0.08) |

The first three cannot be told apart from a coin flip: training four or five times longer did not make them win more matches, and at most they gain one extra point every 30 to 50 hands. The only one that clearly improves is the heads-up AI, which played ten times as many hands as its short version (31 million versus 3). The [league table](#the-standings-the-six-pair-ais-are-close-together) shows the same: the long versions sit slightly above the short ones, but the intervals overlap. A likely explanation is that at 3,000 iterations the team AIs were already close to the best this recipe can learn; we did not test it. What did change is the language, because the long run was trained from scratch.

### 7. They play for points, not to win the match

During training, the reward for each hand is the points it scored. Nobody tells the AI that the match ends at 30, and it shows in the endgame.

<p align="center"><img src="docs/img/probabilidad_de_ganar.png" alt="30 by 30 heatmap: for each score, with your team's points on the vertical axis and the opponent's on the horizontal one, the probability of winning the match, from red (almost certain loss) to blue (almost certain win), with contours at 10%, 25%, 50%, 75% and 90%" width="640"></p>

**How to read it.** Each cell is a score: your points going up, the opponent's going right. The color is how many matches out of 100 your team wins from there if both teams play like the signaling AI: blue, almost all; red, almost none; white, half. In backgammon this is called an equity table. We estimated it by playing 3,000 hands from each of the 900 scores and solving backwards from 30; the standard error of each cell is 0.14 percentage points on average and 0.9 at most.

With the opponent on 29, every point of your own matters: at 25 you win 6.8% of matches; at 27, 18.6%; at 28, 24.7%. At 10, less than 0.1%: that match is lost before it is played. As a check we played 5,000 full matches from 27–29, and the AI won 18.4% (17.4% to 19.5%).

**What the AI does in those endgames.** With the opponent on 29, any point you give away ends the match: declining a truco or folding loses on the spot. Accepting is never worse, because even with a bad hand it leaves some chance. We had the signaling AI play itself from fixed scores, 20,000 hands and 5,000 matches per score, and looked at how it answers the first truco called against it:

| Score of the team we look at | Wins the match | Declines the truco |
|---|---|---|
| 0–0 | half | **45.9%** (45.2% to 46.5%) |
| 10, opponent 29 | 0 of 5,000 (under 0.1%) | 44.3% (43.2% to 45.4%) |
| 27, opponent 29 | 18.4% (17.4% to 19.5%) | **42.9%** (41.8% to 44.0%) |
| 29–29 | half | 0.6% (0.2% to 1.4%) |

At 27 against 29, the AI declines the truco almost as often as at 0–0, and every decline hands the match to the opponent. At 10 against 29 it declines about as often, but there it makes no difference. The AI trained with spies and the no-signal AI do the same: at 27 against 29 they decline the truco 41.9% (40.8% to 42.9%) and 48.2% (47.1% to 49.3%) of the time.

It does not ignore the score entirely. At 29–29 it almost never declines the truco, and it does guard the envido: it declines it 53.8% of the time at 0–0 (53.1% to 54.5%) and 6.1% at 27–29 (5.7% to 6.5%). Why it treats 29–29 differently from 27–29, we do not know: at 29–29 truco is rarely called (845 times in 25,000 hands), so those are few situations and unlike the usual ones.

A likely explanation is the reward: in points, declining a truco with a bad hand is a good deal, since you lose 1 instead of risking 2. In the match, at 27–29, that point is the last one.

**We tried to fix it, and it half worked.** We changed the reward: instead of the hand's points, the AI is paid the change in its probability of winning the match, read from the table above. Summed over a match, that reward equals "won or lost" minus a constant, so it is potential-based reward shaping and the best policy becomes the one that wins matches. For a clean comparison, two versions started from the same long model and trained 2,000 more iterations: one with the new reward and a **control** with the usual points reward. We did the same with the heads-up AI, and repeated everything with five seeds. The numbers are the average of the five, with a 95% interval in parentheses based on how much they change from seed to seed.

| AI with signals | Match reward | Points control |
|---|---|---|
| Declines the truco trailing 27 to 29 | **27.8%** (24.1% to 31.5%) | 43.8% (43.1% to 44.6%) |
| Wins the match from 27 to 29, against the original | 20.3% (19.9% to 20.7%) | 18.1% (17.4% to 18.8%) |
| Wins against the rule-based player | 72.6% (69.7% to 75.5%) | 75.5% (72.5% to 78.4%) |
| Head to head | 49.5% (48.5% to 50.4%) | the rest |

The behavior changed as expected in all five seeds, and **it helps right at the end, but not enough to win more full matches**. From 27 to 29, the new-reward version wins 2.1 percentage points more than its control (1.2 to 3.1). Head to head over full matches they tie. In heads-up play a small edge remains: it beats its control 52.8% of the time (51.2% to 54.4%). All five seeds start from the same long-trained model, so they measure the randomness of these 2,000 iterations, not of training from scratch. The math is in [TECNICO](TECNICO.md#recompensa-por-partido) (in Spanish).

**In the demo we fixed it another way.** There, no network may decline a truco or an envido, or fold, when doing so loses the match. Also, the networks learned in matches to 30 and misread how much was left in matches to 15: with 5 points to go, they believed there were 10. Now they see a match to 15 as the second half of a match to 30. And heads-up uses the version trained with the match reward. With all three changes, in matches to 15 it beats the heads-up AI previously in the demo in **56.2%** of 8,000 matches (55.1% to 57.3%). The measurements in the rest of this page are of the networks without that rule.

## Why each bot beats the other

Counting wins does not explain a result. The [`comparar.py`](scripts/comparar.py) tool plays 2,000 duplicate matches between two bots and measures two things:

- **Where each point comes from.** In truco there are four ways to score: winning the envido, winning the hand by playing the cards, the opponent declining your truco, or the opponent folding. It counts how many points per hand each side gets from each source.
- **How each one plays.** How often it calls envido or truco, how often it bluffs (calls envido with under 25, or truco with no card better than a two), how often it accepts when called, and how often it folds.

Each experiment was played separately, with its own deals, so the same matchup can show up as 75.1%, 76.2% or 76.9% depending on the table: the difference is within the margin of error.

### Against the rule-based player: they pressure it and it folds

<p align="center"><img src="docs/img/fuentes_vs_clasico.png" alt="Points per hand that the signaling AI, the no-signal AI and the AI trained with spies get against the rule-based player, split into envido, cards, declined truco and folding" width="760"></p>

| How it plays | Signaling AI | No-signal AI | Rule-based player |
|---|---|---|---|
| Calls envido first | 61% of hands | 71% | 19% to 20% |
| …with under 25 (bluffing) | 43% of those | 50% | 8% to 9% |
| Calls truco | 42% of hands | 64% | 25% to 31% |
| Declines when called truco | 48% | 54% | **68% to 72%** |
| Declines when called envido | 52% | 52% | **76% to 77%** |
| Folds | 20% of hands | 13% | 0% |

The rule-based player has a weak spot: **it folds under pressure**. It declines three envidos out of four and seven trucos out of ten, and the AIs learned to exploit that. They call a lot, sometimes with nothing, and collect the points from the declines: the biggest block in the chart. In exchange, when the hand is bad, they fold and lose little. The rule-based player never folds, and when it accepts it usually has the cards: it wins between 65% and 72% of the envidos that are played. (The rule-based column has two numbers because it played two tables, one against each AI.)

### The no-signal AI gets more points from the rule-based player: it presses harder and is not confused by spying

On the same deals, the no-signal AI beats the rule-based player **76.7%** of the time (74.8% to 78.5%) and the signaling AI **75.1%** (73.2% to 77.0%). In matches they cannot be told apart, since the intervals overlap, but the no-signal AI gets more points per hand: +0.36 (0.34 to 0.38) versus +0.30 (0.28 to 0.32). Odd, given how much signals are worth. The investigation has two parts.

**The signaling AI gets a little confused spying on the rule-based player.** The rule-based player uses the traditional truco signals, and when the AI catches them it reads them with its own dictionary: like hearing another language and thinking it is yours. We tested it by breaking one thing at a time, again with duplicate matches:

| Signaling AI against the rule-based player… | Wins |
|---|---|
| Normal | 76.2% |
| **Never seeing the rule-based player's signals** | **78.8%** |
| Seeing noise instead of the rule-based player's signals | 78.2% |
| With its partner's signals shuffled | 56.4% |
| Always making the same gesture | 47.1% |

Spying on the rule-based player costs it 2.6 matches out of 100 (−0.2 to 5.4): it probably costs something, but with 1,000 matches it cannot be told apart from zero. Without spying, it reaches the same level as the no-signal AI. And its partner's signals are crucial: without them it drops almost to half. The AI trained with spies behaves similarly: from 72.1% it goes up to 74.6% without spying.

**The no-signal AI presses harder.** Since it does not know what its partner holds, it learned to push more: it calls truco in 64% of hands, versus 42% for the signaling AI. Against an opponent that folds, that pays: it gets +0.34 points per hand from trucos the rule-based player declines, versus +0.26.

### Head to head: nearly a tie, and the difference is in the envido

Against each other, in matches, it is nearly a tie: the signaling AI wins **51.8%** (49.6% to 53.9%). In points it has a small edge, +0.03 per hand (+0.01 to +0.05). On envido it gains +0.07 per hand: it calls envido first half as often as the other (23% of hands versus 51%), bluffs less (32% of those versus 47%), and wins 65% of the envidos played. A likely explanation is that its envido signals (the pie's eyebrows, the segundo's kiss) tell it when it pays off. But it gives almost all of that back by folding, which it does almost twice as often (23% of hands versus 12%) at a cost of 0.08 per hand.

### The rule-based player also plays better with signals

The rule-based player with its signals beats its mute version **67.7%** of the time (65.6% to 69.7%), and the whole difference comes from the truco. Since its partner tells it when it holds an ancho or a siete bravo, it calls truco more often (47% of hands versus 33% for the mute version), and the mute player, knowing nothing, declines 82% of the trucos called against it.

### Heads-up: the neural network beats the game-theory bot, narrowly

For two-player truco there are two self-taught bots, each in its own way:

- **The heads-up AI** is a neural network like the team ones, trained one against one: it played 31 million hands against copies of itself.
- **The game-theory bot** is not a network but a table built with the method behind poker bots (MCCFR, see the glossary), over five million deals. To fit in memory it groups similar situations: to it, 27 and 28 envido are the same, and it sees the score in only two buckets.

<p align="center"><img src="docs/img/fuentes_mano_a_mano.png" alt="Bars of points per hand in favor of the heads-up AI and the game-theory bot against the rule-based player, split into envido, cards, declined truco, folding and total" width="720"></p>

| Heads-up against the rule-based player | Heads-up AI | Game-theory bot |
|---|---|---|
| **Wins** | **83%** (82% to 85%) | **76%** (75% to 78%) |
| Points per hand ahead | +0.33 | +0.24 |
| Of which from envido | **+0.21** | +0.16 |
| …and from playing the cards | **+0.20** | +0.16 |
| Calls envido first | 58% of hands | 53% |
| …with under 25 (bluffing) | 45% of those | 43% |
| Rule-based player declines the envido | 81% | 81% |
| Folds | 23% of hands | 23% |

Both use the same recipe as the team AIs: call a lot, bluff often and fold when the hand is bad. From trucos the rule-based player declines they get the same. **The difference is in envido and card play**, where the network does better. A likely explanation is that the network sees the exact cards and score, while the table sees them grouped.

Head to head, the network beats the table **54%** of the time (52% to 56%), a small edge. It gets more from card play and a bit more from envido, but the table wins more trucos: the network declines 48% of the trucos called against it, the table 40%.

### The standings: the six pair AIs are close together

<p align="center"><img src="docs/img/liga.png" alt="Elo ranking of the team league: the three long-run AIs, their short versions, the rule-based player, the mute rule-based player and the random player, each with its confidence interval" width="640"></p>

We ran a league: six team AIs (the three long-run ones and their short versions) played 400 matches against each of the others, against the rule-based player, the mute rule-based player and the random player. Ratings are **Elo** (fitted with Bradley-Terry), as in chess: a 200-point gap means winning about 3 games out of 4. With the rule-based player at 0, the six AIs land between +139 and +177: the three long ones between +157 and +177, slightly above their short versions (+139 to +154), though the intervals overlap. The mute rule-based player sits at −84 (−101 to −67) and the random player at −323 (−350 to −302). In the heads-up league, the heads-up AI is at +188 (+161 to +218) and the game-theory bot at +152 (+124 to +180).

## Three more experiments

**How much can each AI be exploited?** We trained a new network against each frozen bot, with the sole goal of beating that one. All of them found a way: they beat the AI with signals in **64.2%** of matches (62.1% to 66.3%), the AI with spies in 65.5%, the no-signal AI in **74.9%**, the heads-up AI in 71.5%, the game-theory bot in 66.2% and the rule-based player in 97.2%. So our AIs play well but are far from unbeatable. These are lower bounds: an opponent trained for longer could win more.

<p align="center"><img src="docs/img/explotabilidad.png" alt="Left, matches won by each network trained only to beat one opponent, as training goes on. Right, where it ended: 64.2% against the AI with signals, 65.5% against the AI with spies, 74.9% against the no-signal AI, 71.5% against the heads-up AI, 66.2% against the game-theory bot and 97.2% against the rule-based player" width="860"></p>

**Do they go quiet gradually or all at once when spied on?** We trained 18 smaller teams, three per spying level from 0% to 75%. What they say about the envido fades gradually, from 0.30 bits with no spying to 0.01 when 75% of the gestures are caught. What they say about the best card also ends near zero (0.02), but in between the teams came out very different, and three per level are not enough to draw the curve precisely.

<p align="center"><img src="docs/img/barrido_espias.png" alt="Information carried by the signal against the probability that opponents see each gesture: for the envido it falls from 0.30 bits to 0.01; for the best card it goes from 0.22 to 0.02, with a peak of 0.39 at 10% and large differences between seeds" width="640"></p>

**How much is the conversation worth?** Ten teams signaled all at once, without seeing their partner's signal until the end, and another ten signaled in order. The signal stopped depending on the partner's, as it should. Against the rule-based player, teams that converse win 71.2% (68.8% to 73.7%) and the others 68.6% (66.3% to 71.0%). That is 2.6 percentage points in favor of conversing, but with ten teams of each kind the gap can still be chance.

Details are in [TECNICO](TECNICO.md#señas-simultáneas-barrido-de-espías-y-explotabilidad) (in Spanish).

## How to play the demo

The demo uses the long-run models, the same ones behind the measurements above, except heads-up: there it plays the version that kept training with the match reward (see [finding 7](#7-they-play-for-points-not-to-win-the-match)), which beats the rule-based player 87 times out of 100. Its interface is in Spanish.

1. Go to **[francataldi.github.io/truco-senas](https://francataldi.github.io/truco-senas/)** and wait a few seconds: the browser downloads Python and the models.
2. Choose **En parejas** (teams) or **Mano a mano** (heads-up), and **Jugar** (play) or **Mirar** (watch). Under each player there is a paragraph explaining what makes it different and how many matches out of 100 it wins against the rule-based player. That number comes from a separate batch of 2,000 duplicate matches, so it can differ by one or two points from the tables above; the no-signal AI's was measured at a table where nobody signals, which is why it reads 87 instead of 77. You can also play to 15 or 30, set how often opponents catch your signal, and play with open cards.
3. **In teams** you play with the signaling AI as your partner against two opponents. Before each hand you pick a gesture: each button says what your partner will understand if you make it from your seat in the round, and the one the AI would make in your place is marked **sugerida** (suggested). When your partner makes its signal, the demo tells you what it meant, read with the dictionary of the seat it signaled from.
4. **The language panel**, on the right, shows your partner's dictionary: what each gesture announces, how often it is true and how often it is used. At the top there is a selector with the four seats of the round, **Mano, Segundo, Tercero and Pie**. Your seat in the current hand comes selected and highlighted with the word "vos" (you), and your partner's says "compañero" (partner). Tapping another seat shows how the same gestures change meaning (that is [finding 1](#1-they-invented-a-language-and-it-is-a-conversation-each-seat-in-the-round-has-its-own-dictionary)), and a link shows the average over the four seats. Each gesture is named with the same rule as the table in finding 1, plus a few extra statements needed to read the rule-based player's signals, such as "ancho de espada". Each seat's dictionary ignores the partner's signal, so for the tercero and the pie it shows the most common meaning: for example, if the mano announced an ancho or a siete bravo, the tercero's "mouth to the right" no longer announces anything, even though the panel says "a lo sumo un dos" (a two at best). The **Rivales** tab shows the opponents' language.
5. **Heads-up** you play alone against the bot of your choice. The heads-up AI, the neural network, comes preselected because it beats the rule-based player by the widest margin, but you can also play the game-theory bot, the rule-based player or the random player. There are no signals, since there is no partner.
6. **Qué piensa la IA** (what the AI is thinking) shows what someone who speaks your partner's language would do in your place (heads-up, your own opponent), how confident it is in each move, how many points it expects to score in the hand and, in teams, what it believes your partner holds. What the others were thinking is revealed when the hand ends, so their cards stay hidden. That is also when you see everyone's cards and whether each signal delivered what it announced.
7. **Watch** lets the bots play on their own, at the speed you choose.

<details>
<summary><b>Never played truco? The rules in 1 minute</b></summary>

- Played with a Spanish 40-card deck (no 8s, 9s or jokers), in teams of two or one against one, to 30 points.
- Each player gets 3 cards and there are 3 tricks: whoever takes 2 wins the hand.
- Cards are not ranked by number but by a fixed hierarchy. From highest to lowest: ace of swords and ace of clubs (the **anchos**), 7 of swords and 7 of coins (the **sietes bravos**), the threes, the twos, the other aces, the kings (12), knights (11) and jacks (10), the other sevens, sixes, fives and fours.
- **Truco:** a call that raises the value of the hand (truco 2, retruco 3, vale cuatro 4). The opponent accepts ("quiero") or declines and gives up the points.
- **Envido:** before the first trick, a side bet on who has more points, adding two cards of the same suit plus 20.
- **Folding** ("irse al mazo"): giving up the hand and handing the opponent whatever it was worth so far.
- **Signals:** in teams, each player makes one before the hand, in playing order. Opponents sometimes see it, as at a real table.
- **Simplifications:** only the opponent next to the caller answers; folding in the first trick gives 1 point even if no envido was called; in teams, if one player folds the hand ends for both, whereas in real truco the partner can keep playing; the falta envido is worth what the leader needs to win; no flor.

</details>

<p align="center"><img src="docs/img/demo.jpg" alt="The demo on a computer: the score and what the AI is thinking on the left, the table with the cards in the middle, and the hand's signals with the partner's dictionary on the right" width="600"> <img src="docs/img/demo_celu.jpg" alt="The demo on a phone: the table at the top and the eight gestures to choose a signal below, with the suggested one marked" width="190"></p>

## Glossary

| Term | In plain words | In this project |
|---|---|---|
| **Artificial intelligence (AI)** | A program that does something that seems to require intelligence, like playing cards well. | The players that taught themselves. |
| **Machine learning** | Making a program learn from experience instead of hand-writing its rules. | The AIs learned by playing; nobody programmed when to call. |
| **Neural network** | A huge formula with many adjustable knobs. Information goes in, a decision comes out. | About 900,000 knobs. What the player sees goes in; how good each move is comes out. |
| **Parameters** or weights | The network's knobs. Learning means finding where to set them. | They start random and are adjusted after each batch of hands. |
| **Training** | Adjusting the knobs by looking at results. | About five hours of compute and 61 million hands for the main team. |
| **Run** | One complete training, start to finish, with its configuration. | The short run (3,000 iterations) and the long run (12,000), each trained from scratch. |
| **Reinforcement learning** | Learning by trial and error: try, see whether it went well, repeat what worked. Like training a dog with treats. | The reward is the points won in each hand. |
| **Reward** | The number that tells the program whether it did well. | The point difference between the two teams at the end of the hand. In the experiment of finding 7 it is the change in the probability of winning the match. |
| **Probability of winning the match** | Out of 100 matches starting from a given score, how many each side wins. Backgammon players call it *equity*. | The figure in finding 7, estimated by playing 3,000 hands from each score. |
| **Policy** | The way of deciding: for each situation, how likely each move is. | What "Qué piensa la IA" shows: "62% envido, 20% decline…". |
| **Self-play** | Learning by playing against copies of yourself, without human games. | All four seats are the same network. Sometimes it plays older versions of itself so it does not forget how to beat them. |
| **PPO** | The reinforcement learning algorithm we used. It updates gradually, without swerves that would wreck what was learned. | It is what moved the knobs. |
| **Iteration** | One turn of the loop: play a batch of hands and adjust the knobs once. | About 5,000 hands each; the main team did 12,000. |
| **Exploration** | Trying new things even if they do not look best, to find out whether they work. | At first it picks almost at random; over time, more and more what it knows works. |
| **Emergent communication** | Agents inventing a language on their own because it helps with the task. | The signals the AIs invented. |
| **Mano, segundo, tercero and pie** | The order in which the four players at a table play: the mano starts and the pie is last. The mano and the tercero are partners; so are the segundo and the pie. | Signals are made in that order, and each seat has its own dictionary. |
| **Dictionary** | What each word means. | What each gesture announces, and how often it is true, depending on who makes it. |
| **Key** or password | A piece of information two parties share, without which a message cannot be understood. | The coin the segundo flips in the team with spies: without it, the pie's gesture says half as much. |
| **Bits** | A unit of information. One bit is what you learn from the answer to a yes/no question with 50/50 odds. | Its signal carries 0.57 bits about its best card: a bit more than half a yes/no question. |
| **Mutual information** | How much knowing one thing helps you guess another. Zero means it does not help at all. | How much the signal helps guess the cards. It is the measure in bits above. |
| **Accuracy** | How often you guess right. | Guessing the partner's best card: 22% without a signal and 38% with the AI's signal, knowing who made it. |
| **Ablation** | Removing or breaking part of a system to measure how much it contributed. | Shuffling the signals, hiding them or always making the same gesture. |
| **Control** | A version identical in everything except what you want to test, for comparison. | The teams trained without nudges, to see whether the language came from them, and the run that keeps the points reward in the endgame experiment. |
| **Seed** | The number that fixes the randomness of an experiment. Different seed, different roll of the dice. | Five identical teams with different seeds invented five different languages. |
| **Cross-play** | Pairing agents that learned separately to see whether they understand each other. | Partners from different teams: they do not. |
| **Exploitability** | How much the best possible opponent, trained specifically to beat a player, can win from it. | The AI with signals loses 64.2% of matches to it; the no-signal AI, 74.9%. |
| **Win rate** | Out of 100 matches, how many it wins. | The main measure of the whole project. |
| **Confidence interval** (95%) | The range where the true value almost certainly lies, because we played a finite number of matches. More matches, narrower range. | "76.9% (75.0% to 78.7%)". |
| **Wilson interval** | A way to compute the confidence interval of a percentage that works well even near 0% or 100%. | The endgame numbers: "0.6% (0.2% to 1.4%)". |
| **Bootstrap** | A way to compute the confidence interval: redo the calculation thousands of times, resampling the matches already played. | Used for most of the intervals. |
| **Duplicate matches** | Playing each deal twice with the players swapping seats, so the luck of the cards cancels out. Used in tournament bridge. | It made the results much more precise. |
| **Elo** | The chess rating: the gap between two players predicts how often each wins. | The league standings. |
| **Heuristic** or rule-based player | A player hand-coded with fixed rules, with no learning. | The yardstick the AIs are measured against. |
| **Game theory** | The mathematics of decisions when the outcome depends on what the other side does. | The heads-up bot. |
| **Equilibrium** | A way of playing that nobody can exploit by changing their own, like rock-paper-scissors played at random. | What the game-theory bot aims for. |
| **MCCFR** | A game-theory method: the bot plays itself, records how much it regrets not having chosen each other move in every situation, and increasingly picks what leaves the least regret. It is the basis of poker bots. | The game-theory bot played five million deals this way. |
| **Abstraction** | Grouping similar situations so they fit in memory. | The game-theory bot treats "I have 27 envido" and "I have 28" as the same. |
| **Information bonus** | A small reward for making signals that depend on the hand, without saying how. | One of the two nudges. The control showed it was not needed. |
| **Auxiliary head** | An extra task given to the network so it learns something useful. | Predicting the partner's cards. The demo shows it as "Qué puede tener tu compañero" (what your partner may hold). |
| **Pyodide** | Python running inside the browser. | That is why the demo needs no server. |

## For developers

How it is built, how to run it, what each folder holds and the references are in **[TECNICO.md](TECNICO.md)** (in Spanish).

The code is free to use under the [MIT license](LICENSE).

<div align="center"><sub>Made by <a href="https://www.linkedin.com/in/franco-cataldi-gagliardi-2347a9268">Franco Cataldi Gagliardi</a> · also by me: <a href="https://github.com/francataldi/clima-ensambles">a global ensemble weather forecast</a></sub></div>
