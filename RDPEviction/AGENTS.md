1. use simple pytorch, no defensive coding
2. dont write code after thinking of the test, they should be done by subagents who never see what each other do. 
3. only provide a shared SPEC.
4. ill kick your ass if you write bloat commments or docstrings, and make unnecessary abstractions
4. ill break your bone if you rewrite my README
5. bring in TinyLlama and modify its KV Cache handling
    - use some long text seq for prefill
    - apply RDP to key vecs
    - continue inference using the new cache 
    - compare against original model
get me 
kv cache memory reduction 
next token perplexity 
just check against uniform and random token eviction at the same eviction ratio 