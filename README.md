# ThingsThatMakeYourAgentsCry

I am ending the year 2026 with strange things which I came up with during several lunch breaks. 

### LiChaoAttention

This one's the first in the line, and its a slow and bloated piece of ingenuity, which can make your Astra 6.3 agent twitch in pain and agony. Ladies and gentlemen, I introduce you to --- LiChao Attention! 

```py
# we go from 
self.attention = CausaslSelfAttention(config)
# to 
self.attention = LiChaoAttention(config)
```

Basic idea:
1. LiChao tree selects a token
2. Use that token to predict next word 
3. Calculate the loss
4. Backprop uses softmax attention gradients to update weights 
5. Updated weights influence which token LiChao selects next time 

_ROMEO: Where is Juliet?_  
_JULIET: Where is Romeo?_

<img src="assets/lichao_attention.png">

### Ramer Douglas Peuckar for KVCache

This is a fun one. I wanted to draw Maomao from The Apothecary Diaries. Half way into the process, I thought of finding some algorithm which can help me simplify the curves so I could optimally draw her, from there I came across RDP. It works by, 
1. connecting last and first points 
2. finding the point farthest from that line 
3. keeping it if distance goes beyond a threshold 
4. recursively repeat 

Then I thought, if I imagine key vectors (in KVCache) as points in high dimensional space -- then I can use RDP as an eviction strategy! 

Are geometrically redundant vectors also useless for language modelling? 

1. for _Pride and Prejudice_ we outperformed random eviction by 0.85% lower perplexity 
2. For Shakespeare corpus, it ~tied. 

<img src="assets/rdp.png">
