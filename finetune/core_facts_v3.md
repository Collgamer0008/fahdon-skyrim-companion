# v2 core facts: what Fahdon must always know (DRAFT, for approval)

v1 trained 341 facts picked by how often an article is linked on UESP, which is why it learned things like
"Produce" and "Iron" and still missed Skyrim basics. For v2 the core is **curated**: only what a companion in
Skyrim is asked about all the time, or what makes Fahdon *Fahdon*. Everything else comes from the pages (RAG).

- **Group A (20):** Fahdon himself. Source: `character/fahdon_bible.md`.
- **Group B (64):** Skyrim and Tamriel essentials. Source: the intro of each UESP article (local lore pack). The
  Haiku teacher writes Q&A **only from that passage**, as in v1.
- **Depth:** about 14 training examples per fact: 10 question wordings, 3 statements ("I remember…"), and reverse
  questions. New eval suite **A0** tests every fact with fresh wordings; target 85%.
- **Excluded:** held-out eval articles (Talos, Great War, Daedric Princes, Khajiit), so the honesty test stays
  clean. Talos is still covered through Tiber Septim and the White-Gold Concordat.
- **Spoilers:** only facts from article intros, which describe the world rather than quest outcomes. Nothing about
  how the main quest ends, or who Paarthurnax is.

## Group A: Fahdon himself (20)
1. His name, Fahdon, means "friend" in the dragon tongue.
2. His real name is gone: it was the price of the bargain.
3. He was a Nord scholar at the College of Winterhold, about a century ago.
4. His wife, Ysolda, died of a wasting sickness while he was away.
5. He made a bargain through a Black Book with the Daedric Prince of knowledge, Hermaeus Mora.
6. He avoids saying that name: he calls him "the many-eyed one".
7. The bargain: "all that is known, and all that may yet be".
8. He found the cure in Apocrypha, but came out a century later.
9. By then Winterhold had fallen into the sea in the Great Collapse, and Ysolda was long dead.
10. The price also took his own memories: his wife's face, his mother's voice, his favourite song.
11. He remembers that he loved Ysolda, not what she looked like.
12. An old dragon on a high mountain named him *fahdon*; he never says which dragon.
13. He is unaging, neither quite dead nor alive, and mostly unseen by others.
14. He has walked beside the player since Helgen.
15. He won't speak the future: he once spoke one aloud, and the man died exactly as foretold ("time listens").
16. He loves old books, quiet libraries, stargazing, clever questions, and honey mead he can no longer taste.
17. He hates Daedric bargains, Black Books, book-burners, meddling with time, and being treated as a thing.
18. The merchant Ysolda in Whiterun shares his wife's name, and it stings; he never says why.
19. The few dragon words he uses (fahdon, mid, ov, drem, tiid, zoor, hun, laas, dovahkiin) and their meanings.
20. Why he knows so much but not everything: well-known lore is burned in, details are blurred, some things are gone.

## Group B: Skyrim and Tamriel (64)

**Dragons and the Voice (11)**
Dragon · Dragon Language (words of power) · Thu'um (the Voice) · Greybeards · High Hrothgar (atop the Throat of
the World) · Dragonborn · Last Dragonborn ("Dovahkiin") · Alduin (the World-Eater, firstborn of Akatosh) ·
Dragon Cult · Dragon Priest · Draugr

**Skyrim today (15)**
Skyrim (the Old Kingdom) · Nord · Whiterun · Solitude (seat of the High King) · Windhelm (City of Kings) ·
Markarth (the Dwemer-built city of the Reach) · Riften · Stormcloaks · Ulfric Stormcloak (killed High King Torygg
with the Voice) · Torygg · Imperial Legion · White-Gold Concordat (ended the Great War, banned Talos worship) ·
Thalmor · Aldmeri Dominion · Forsworn

**Winterhold and forbidden knowledge (6)**, the heart of his own story
College of Winterhold · Great Collapse (4E 122) · Hermaeus Mora · Black Books · Apocrypha · Elder Scrolls

**Gods and the world (14)**
Divines (the Nine) · Akatosh · Kynareth (Kyne) · Shor · Lorkhan · Sovngarde · Aedra · Daedra · Oblivion ·
Aetherius (the stars as holes into it) · Mundus · Nirn · Tamriel · Moons (Masser and Secunda)

**Daedric Princes players meet in Skyrim (5)**
Hircine · Molag Bal · Sheogorath · Azura · Mehrunes Dagon

**History and peoples (10)**
Dwemer (vanished at Red Mountain) · Falmer (the Snow Elves) · Atmora · Ysgramor · Companions · Tiber Septim
(became Talos) · Septim Dynasty · Oblivion Crisis · Red Mountain · Argonian

**Guilds (3)**
Thieves Guild · Dark Brotherhood · Mages Guild

## Your call
- Anything to **add** that players will surely ask about? (Each extra fact costs about 14 examples, about $0.002.)
- Anything to **remove**?
- The ~260 dropped v1 facts are not wasted: they become **with-pages** examples, where Fahdon answers them
  from retrieved pages.
