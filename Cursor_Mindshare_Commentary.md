# Is Cursor losing developers to terminal agents, and what should it do about it?
### Social Media Analytics Capstone | Shashwat Tripathi | IIM Jammu

---

## The business problem
In 2026 SpaceX agreed to buy **Cursor**, the AI code editor, for about **$60 billion**. At the same time, developer forums are full of posts like *"Is anyone on HN still actually using Cursor in 2026?"*, while command-line coding agents such as **Claude Code** and **OpenAI Codex** take the attention.

A $60B valuation only makes sense if developers keep choosing Cursor. So the question a strategy consultant would be asked is:

> **Is Cursor really losing developer mindshare? To whom, why, and which developers should it fight to keep?**

## Why social media analytics answers it
Sales figures for these tools are private, but developers argue about them in public every day. What developers *say* (how often a tool is mentioned, in what tone, next to which competitor, and in which conversations) is a leading indicator of what they will *buy*.

**Data source: Hacker News (HN)**, the most influential developer forum. Its senior engineers, CTOs and founders are exactly the people who choose tools for their teams. Two practical reasons also decided it:
1. HN pages are **plain HTML**, so they can be scraped with `requests` and `BeautifulSoup`. Our first choice, Trustpilot, returned **403 Forbidden** because of its Cloudflare bot protection.
2. Every HN comment carries an **author** and a **reply position**, which lets us build a real social network of who talks to whom.

## The approach: one story in eight steps

| Step | Business question | Technique |
|---|---|---|
| 1 | Where is the conversation? Collect it | Web scraping: `requests` + `BeautifulSoup` |
| 2 | Who owns the conversation? | Mindshare and switching language with `re`, `pandas`, `WordCloud` |
| 3 | Make the text analysable | Preprocessing: cleaning, tokenising, stopwords, lemmatising, stemming (NLTK) |
| 4 | What do developers talk about, and which products do they name? | POS tagging and Named Entity Recognition (spaCy) |
| 5 | How do developers feel about each tool? | Sentiment, two ways: VADER (lexicon) vs Decision Tree on TF-IDF (machine learning) |
| 6 | Which themes is each tool associated with? | Topic modelling, two ways: LDA with MALLET and LDA with tomotopy |
| 7 | Who competes with whom, and who are the opinion leaders? | Social network analysis (NetworkX): tool co-mention network and developer reply network |
| 8 | What should Cursor do? | Combine all evidence into a positioning map and a recommendation |

Every step follows the same pattern: **what** we do, **why** we chose it, the code, and a **"So what?"** cell that interprets the actual result for the business.

## 0. Setup
**What:** install the libraries that are not pre-installed on Colab, download spaCy's English model, and import everything in one place.

**Why one import cell:** the audience can see the whole toolkit at a glance, grouped by stage: collection, handling, preprocessing, NER/POS, sentiment, topics, networks. If a library is missing, it fails here and not halfway through the analysis.

> **Code:** Install the libraries Colab does not ship with, and download spaCy's small English model (used for POS and NER)

> **Code:** Data collection

## 1. Data collection: scraping Hacker News with BeautifulSoup

**What:** download every comment from the largest 2026 HN discussions where developers compare AI coding tools.

**Why HN, and why not Amazon or Trustpilot?**
- Amazon review pages need a login, and Trustpilot returned **403 Forbidden**: Cloudflare blocks scripts. Using an official API instead would have meant a less transparent, pre-packaged data source.
- HN serves plain HTML with no bot wall, so `BeautifulSoup` can read it directly and every step of the collection is visible in the code.
- The audience is right: HN commenters are senior developers and tech decision-makers.

**Which threads, and why these?** We chose "Ask HN" threads where developers describe their *own* setup. That is first-hand usage, not news commentary. We also added the one thread that asks about Cursor directly. Together they cover adoption ("what's your setup"), satisfaction ("how is it going"), and churn ("is anyone still using Cursor").

> **Code:** The five HN threads we scrape: thread ID (from the URL news.ycombinator.com/item?id=...) -> thread title

**How an HN page is built.** Before writing a scraper, we inspect one page to find where the data lives. Each comment is a table row `<tr class="athing comtr">`. Inside it:
- the **author** is an `<a class="hnuser">` tag
- the **text** is a `<div class="commtext">` tag
- the **reply depth** is written as `indent="0"`, `indent="1"`, and so on. A comment at depth 2 is a reply to the comment at depth 1 just above it. That is how we rebuild **who replied to whom** for the network analysis in Step 7.

**Result of the test:** status code **200** (page received), and **719** comment rows on the biggest thread.

> **Code:** Test on ONE page first: download it, parse the HTML, and count the comment rows. A browser-like User-Agent identifies the request politely.

> **Code:** A safe reader for one comment row. Deleted or flagged comments have no author or text, so it returns None for them instead of crashing. If the usual tag is missing it falls back to regular expressions (the author's profile link, the indent attribute).

**Result:** of 719 rows, **718 were readable and 1 was skipped** (a flagged comment with no author). An earlier version of the code crashed on exactly this row, which is why the safe helper exists.

**Scaling up.** Next we wrap the page-reading logic in a **function** so the same code runs on every thread. Two design choices:
- **Pagination:** big HN threads are split over pages (`&p=2`, `&p=3`, ...). The function keeps requesting pages until a page brings *no new* comments, so it works for any thread size without hard-coding a page count.
- **Ethics and robustness:** HN's `robots.txt` asks automated clients to wait **30 seconds** between requests, and we respect it. We also keep a set of seen comment IDs, so a comment can never be counted twice.

> **Code:** Scrape one whole thread: loop over its pages, parse every row with parse_comment_row(), and record who each comment replies to (the last author seen one level higher).

> **Code:** Run the scraper on all five threads, then: - drop very short comments (under 20 characters, e.g. "+1" or "this"), which carry no analysable opinion - drop exact duplicates - save a CSV copy so the analysis can be re-run without scraping again

**So what?** The scrape collected **1,503 usable comments** written by about 570 developers:

| Thread | Comments collected |
|---|---|
| What's your current AI agentic setup? | 718 |
| How is AI-assisted coding going for you professionally? | 616 |
| What is your (AI) dev tech stack / workflow? | 136 |
| Is anyone on HN still actually using Cursor in 2026? | 53 |
| Are agents still writing most of your code? | 4 |

Every thread fit on one page, so the loop stopped correctly at page 2. The table preview already shows the reply structure: `fhub` replies to `thefourthchime`, who replies back. This is the raw material for the network in Step 7.

The very first comment already tells our story: *"I used to use Cursor, then Codex, but since Opus 5.5 came out, I just use the Claude IDE."* The rest of the notebook tests whether that one voice is typical.

## 2. Measuring mindshare and switching
**What:** tag each comment with the tools it mentions, then measure (a) **mindshare**, the % of comments that mention each tool, and (b) **switching language**, the % of a tool's mentions that also talk about switching, moving, leaving or cancelling.

**Why:** mindshare is the marketing measure of *share of voice*, a leading indicator of market share. Switching language shows whether a tool is being *left* or *adopted*. Together they give a first answer to "is Cursor losing developers?"

**How:** a small dictionary of regular expressions. `\b` means "whole word only", so "cursor" does not match "precursor". Some tools have several names (Gemini/Antigravity, JetBrains/IntelliJ), so one pattern covers all of them.

> **Code:** Tag every comment with a 0/1 column per tool (1 = the comment names that tool), then mindshare = share of all comments that mention the tool, in %.

> **Code:** Switching language: flag comments that talk about switching / moving / leaving / cancelling, then for each tool compute what % of ITS mentions carry that language.

> **Code:** Word cloud of the comments that mention Cursor: the most frequent words appear largest

**So what?**

**1. Cursor has lost the conversation.** It is mentioned in only **6.1%** of comments, sixth place:

| Tool | Mindshare | Switching language |
|---|---|---|
| Claude Code | **33.5%** | 14.7% |
| Codex | 12.8% | 17.6% |
| ChatGPT/GPT | 8.3% | 22.6% |
| OpenCode | 7.5% | 19.6% |
| DeepSeek | 6.7% | 22.0% |
| **Cursor** | **6.1%** | **24.2%** |
| Gemini | 4.5% | 10.4% |
| Copilot | 3.4% | 19.6% |

**2. Cursor is talked about as a tool people are leaving.** **24.2%** of Cursor mentions contain switching language. That is the highest of any major tool, and well above Claude Code (14.7%) and Codex (17.6%). Only the small tools Zed (40.7%, 27 mentions) and Aider (27.3%, 11 mentions) are higher, and their samples are tiny.

**3. Where the attention went:** to terminal agents (Claude Code, Codex, OpenCode) and to cheap models (DeepSeek). The market has moved from *AI inside an editor* to *agents that do the work*.

*Caveat:* two of the threads ask about agent setups, so they lean towards agent tools. "cursor" can also mean the text cursor, which adds a little noise to Cursor's count.

## 3. Text preprocessing
**What:** turn raw, messy comments into clean, standardised tokens, through a pipeline of small functions applied in order: lowercase, remove links, newlines, numbers, punctuation and extra spaces, remove stopwords, then lemmatise. A second, **stemmed** version is created for the TF-IDF model.

**Why each choice:**
- **Noise removal:** links, numbers and punctuation would each become a useless column in the document-term matrix, making it bigger, sparser and slower.
- **Stopwords:** words like "the" and "is" appear everywhere and tell us nothing. We also added forum filler words (like, use, get, would, really) that appear in almost every comment.
- **Lemmatising vs stemming:** lemmatising keeps real dictionary words ("models" becomes "model"), so it is used for word counts people will read. Stemming cuts more aggressively ("interesting" becomes "interest"), so it merges more variants into one column for the machine-learning model.
- **VADER gets the raw text, not the cleaned text.** VADER uses capitals, punctuation and emojis ("NEVER again!!!" is angrier than "never again"), so cleaning would destroy its signal.
- **Writing it as a pipeline** of one function per step makes every step testable and easy to switch on or off.

> **Code:** One function per cleaning step, chained together in clean_up_pipeline() so every comment gets the same treatment in the same order

> **Code:** Show each step on one real comment, so the effect of cleaning is visible

> **Code:** Apply the pipeline to all 1,503 comments: 'clean' (lemmatised) for counts, 'stemmed' for TF-IDF. Then list the 30 most frequent meaningful words in the whole conversation.

**So what?**
- The before-and-after example shows the pipeline working: *"I used to use Cursor, then Codex, but since Opus 5.5 came out..."* becomes `used cursor codex since opus came claude ide...`. The meaning-bearing words survive and the noise is gone.
- **The top words describe a market that has moved from autocomplete to agents:** code (1,104), **claude (931)**, work (801), **agent (669)**, ai (603), model (523), ... **review (257)**, **plan (219)**, **harness (204)**.
- "review" and "plan" in the top 30 show that developers now spend their time **planning work for AI and reviewing what it produced**, not typing code. Any product strategy has to start from that shift.
- "claude" is the second most frequent word in the whole corpus, which independently backs up the mindshare result.

## 4. Part-of-speech tagging and Named Entity Recognition
**What:** spaCy's English model labels every word with its part of speech (noun, adjective, verb, ...) and finds named entities (organisations, products, money amounts, ...).

**Why:**
- **Nouns** tell us *what* people talk about, and **adjectives** tell us *how* they describe it. Comparing them across Cursor, Claude Code and Codex shows how each tool is *perceived*.
- **NER** lets the model *discover* products and companies on its own, without our dictionary. It is an independent check that Step 2 did not miss an important competitor. **MONEY** entities measure how much price matters.

**How:** `nlp.pipe()` processes all comments once and the results are reused below. We keep only comments that mention a given tool, filter tokens by `pos_`, and count them with `Counter`.

> **Code:** Run spaCy on every comment once (slowest step); 'documents' is reused for POS and NER below. Then visualise entities in one comment.

> **Code:** Helper: top words of one part of speech, only in comments that mention a given tool. Then compare the ADJECTIVES used around the three leading tools side by side.

> **Code:** Same comparison for NOUNS: what developers talk about around each leading tool

> **Code:** Count named entities of chosen types across all comments. Here: organisations and products the model finds by itself

> **Code:** MONEY entities: which prices and amounts developers mention

**So what?**

**1. Cursor is described differently.** Its most frequent adjective is **"local" (25)**, ahead of "good" (23). For Claude Code, **"good" (124)** is by far the top adjective, followed by "personal" (106), the language of a personal daily tool. Codex also leads with "good" (61). Cursor's conversation is about *setup* (running models locally), not about how good the tool is.

**2. Cursor is discussed in terms of cost.** **"subscription" (17)** and **"month" (16)** are in Cursor's top 15 nouns. For Claude Code the nouns are about work getting done: work (254), agents (151), projects (98), tasks (93). Cursor is judged as a *monthly bill*, Claude Code as a *worker*.

**3. NER confirms the competitive set, and Cursor is missing from it.** The organisations and products spaCy found by itself are led by **Claude (75), OpenCode (43), OpenRouter (34), VSCode (26), GLM (26), GPT (23), DeepSeek (22)**. Cursor does not reach the top 20. OpenRouter, GLM and DeepSeek show developers shopping around for *cheaper models*, which is price pressure.

**4. Price tiers are part of the conversation.** The most frequent MONEY amounts are **100 and 20 (36 mentions each)** and **200 (19)**: the $20, $100 and $200 monthly plans of the AI coding tools. Developers compare plans at these price points, so pricing is a real battleground.

*Limitation:* the small spaCy model mislabels some tech terms. It tags "LLM", "API" and "CLI" as organisations and some product names as people. We read the entity lists with that in mind.

## 5. Sentiment analysis, two ways
**What:** measure how positive or negative each comment is, with two fundamentally different methods, then compare them:
- **5a. Lexicon-based (VADER):** a ready-made dictionary of word polarities plus rules for capitals, punctuation, negation and emojis. No training needed.
- **5b. Machine-learning-based (Decision Tree on TF-IDF):** a model that *learns* from labelled examples which words predict a negative comment.

**Why two methods:** a lexicon is general-purpose and transparent but does not know domain words. An ML model can learn domain vocabulary but needs labels and can overfit. Comparing them shows how far we can trust each one.

### 5a. Lexicon based: VADER
VADER gives each comment a **compound score** from -1 (very negative) to +1 (very positive). We use the standard thresholds: at least +0.05 is positive, at most -0.05 is negative, anything between is neutral.

> **Code:** Score every RAW comment with VADER and label it positive / neutral / negative using the standard ±0.05 thresholds

**VADER result:** **1,028 positive (68%), 258 negative (17%), 217 neutral (14%).** HN developers are mostly constructive. They describe their setups and share tips, and complaints are a minority. That imbalance matters for the ML model below.

### 5b. Machine learning based: Decision Tree on TF-IDF
**The challenge:** HN comments come with **no human sentiment label** (no star rating). We solve this with **weak labels**, a common practical technique:
1. Take only the comments where VADER is *very sure* (compound at least +0.5 or at most -0.5) and use those as training labels (1 = negative, 0 = positive).
2. Turn the stemmed text into a **TF-IDF matrix**. `CountVectorizer(min_df=5)` builds the bag of words, keeping words used in at least 5 comments. `TfidfTransformer` then down-weights words that appear everywhere and up-weights rare, distinctive words.
3. Split 80/20 into train and test (stratified, so both have the same share of negatives), and train a Decision Tree limited to depth 5 to avoid overfitting.
4. Let the tree judge **all** comments, compare it with VADER, and read the disagreements.

**Why a Decision Tree:** it is interpretable. The tree diagram shows exactly which words drive a "negative" decision, and that is a business insight in itself.

> **Code:** Build the TF-IDF document-term matrix from the stemmed text (rows = comments, columns = words)

> **Code:** Weak labels: train only on comments VADER is very sure about (|compound| >= 0.5). 80/20 stratified split, Decision Tree with max_depth=5, then evaluate on the held-out 20%.

> **Code:** Draw the tree: each box shows the word (stem) and the TF-IDF threshold used to split the comments

**What the plain tree tells us:**
- Accuracy on held-out comments is **85.5%**. That looks good, but **always guessing "positive" would score 87.3%** (144 of 165 test comments are positive). So the tree is *worse than a naive guess*.
- It caught only **2 of 21 negative comments (recall 10%)**. This is the classic **accuracy trap** on imbalanced data: with only about 1 negative in 8, the tree learns to say "positive" almost every time.
- The tree's splits still teach us something: **"lost"**, **"forc"** (force), a swear word, and **"queue"** drive negative predictions. "queue" is domain-specific (waiting for agents, rate limits), and a general lexicon would never treat it as negative.

**Attempted fix:** retrain the same tree with `class_weight="balanced"`, which makes a missed negative comment count as much as all the positives together.

> **Code:** Same tree, but class_weight="balanced": errors on the rare negative class are weighted up. Compare with the plain tree and the majority-guess baseline.

> **Code:** Apply the (balanced) tree to ALL 1,503 comments and measure how often it agrees with VADER

> **Code:** Read a sample of comments where the two methods disagree, to judge which one is right

> **Code:** Sentiment by tool: average VADER score, % negative by VADER, and % negative by the Decision Tree

**So what?**

**1. Balancing overcorrected.** The balanced tree catches **20 of 21 negatives (recall 95%)**, but it now calls most positive comments negative too. Accuracy falls to **37%**, precision on negatives is **16%**, and it agrees with VADER on only **35.2%** of all comments (it flags 1,202 of 1,503 as negative). The plain tree was too timid and the balanced tree is too aggressive.

**2. Why the ML model struggles here:** only about 105 confident negative comments exist (84 in training), spread across 1,724 sparse word columns. A depth-5 tree can only use a handful of words, so it cannot capture sentiment that is spread across many words and sarcasm.

**3. The disagreements show the tree's errors.** It flags neutral, technical comments as negative, for example *"Claude code + very opinionated type script..."* (VADER +0.44) and a structured list of agent output categories (VADER +0.54). VADER is right on these.

**4. Conclusion of the comparison:** **VADER is the more reliable method for this data**, so the tool-level conclusions below use VADER. The Decision Tree is still valuable as a *diagnostic*: it reveals domain words like "queue" and shows that with weak labels and heavy imbalance, an ML model needs far more labelled data than a lexicon does. With more time, the next step would be to hand-label a few hundred comments.

**5. Sentiment by tool (VADER):**

| Tool | Avg compound | % negative |
|---|---|---|
| Copilot | 0.565 | 15.7% |
| DeepSeek | 0.507 | 8.0% |
| OpenCode | 0.480 | 15.2% |
| Codex | 0.460 | 14.5% |
| **Cursor** | **0.457** | **17.6%** |
| Claude Code | 0.419 | 15.5% |
| ChatGPT/GPT | 0.384 | 21.0% |

- **Cursor is discussed more negatively than its two main rivals**: 17.6% negative vs 15.5% for Claude Code and 14.5% for Codex.
- **Claude Code has the lowest average tone of the big tools (0.419)** but the most mentions. It is the tool people *use* the most, so it collects the most complaints about limits, cost and mistakes. That reads as heavy engagement, not rejection.
- The Decision Tree column (60 to 80% negative for every tool) is not used, for the reasons above.

## 6. Topic modelling, two ways
**What:** Latent Dirichlet Allocation (**LDA**) assumes every comment is a *mixture of topics*, and every topic is a *mixture of words*. It discovers the themes of the conversation without being told what to look for.

**Why two implementations:**
- **MALLET** (through `little_mallet_wrapper`) and **tomotopy** both run LDA, but they are independent implementations with different sampling code and settings.
- **If two independent runs find the same themes, the themes are real**, not an accident of one random run. This is our robustness check.

**How:** both models get identical input (`little_mallet_wrapper.process_string`, which lowercases and removes stopwords, punctuation and numbers) and the same number of topics (**8**). We chose 8 because it gives themes that are distinct enough to name: fewer merged unrelated themes, and more split themes into near-duplicates.

> **Code:** Prepare the same cleaned input for both topic models and print dataset statistics

### 6a. LDA with MALLET (little_mallet_wrapper)
**Data check:** 1,503 documents, **46.6 words per comment on average**, and a vocabulary of **9,121 words**. That is enough text per document for LDA to find stable themes.

> **Code:** Download the MALLET toolkit (Java), train an 8-topic LDA model on all comments, and print the top 10 words of each topic.

### 6b. LDA with tomotopy
We train for 100 iterations, printing progress every 10, with a fixed **seed (77300)** so the result can be reproduced. The model's fit is reported as log-likelihood per word: **-8.418**.

> **Code:** Train an 8-topic LDA model with tomotopy (fixed seed for reproducibility), 100 iterations, and print the top 10 words of each topic. 'kept' remembers which comments went into the model.

**Comparing the two models and naming the topics.** Topic numbers are arbitrary, so we match topics by their words:

| Business theme | MALLET topic (top words) | tomotopy topic (top words) |
|---|---|---|
| **Tool & harness choice** | 4: claude use models code codex agent using work opencode | 2: use claude models codex opencode using agent harness personal work |
| **Agent workflows & setup** | 3: https github agents agent run repo open files work sessions | 0: https agent agents run work github claude workflow app running |
| **Code review & testing** | 7: code review claude write one design tests plan model codebase | 6: code review team software new project model one make prompt; 5: write tests see output |
| **Experience & time** | 6: like work code time use things get good think | 1: time much feel pretty need many even coding right useful; 7: like think way people would good |
| **Engineering teams & quality** | 5: software engineers product engineering people quality | 6 (team, software, project) |
| **Installing & versions** | 0: version install python system manager need app | - |
| **What people build** | 2: data text image software app local web voice game | 3: code work still things projects |
| **Mixing tools for tasks** | - | 4: using different like really use enough everything tasks |

**Five themes appear in both models** (tool choice, agent workflows, code review and testing, experience, engineering teams), so these are robust. MALLET topic 1 (workflows, phase, media, marketing) is a weak mixed topic, which is normal for LDA on short texts.

The code below gives the tomotopy topics their business names and draws a **heatmap**: for the comments that mention each tool, the average share of each topic.

> **Code:** Give each tomotopy topic a business name, then build a tool x topic heatmap: for the comments mentioning each tool, average share of each topic.

**So what?** The heatmap works as a **positioning map of themes**:
- **"Tool & harness choice" is the biggest theme for every tool**, strongest for **OpenCode (0.35)**, Codex (0.29) and Gemini (0.29). The live conversation is about *which model and which agent harness to use*, and the open, model-agnostic tools own it.
- **Cursor scores highest of all tools on "Mixing tools for tasks" (0.14, against 0.10 to 0.11).** Developers mention Cursor as *one tool among several*, used for some tasks, rather than as their main environment.
- **Cursor, Claude Code and Copilot score higher on "Code & projects" (0.15)**, so editor-based tools are still linked to hands-on project work. That is Cursor's remaining territory.
- **"Code review" is a shared theme across all tools (0.10 to 0.12)**. Reviewing AI output is now a universal job, and no tool owns it yet. That is an open positioning opportunity.

## 7. Social network analysis
Text analysis treats every comment on its own. Network analysis looks at **relationships**: which tools are compared with each other, and which developers connect the conversation.

### 7a. Competitive network: which tools are mentioned together?
**What:** **nodes** are tools. An **edge** links two tools mentioned in the same comment, and its **weight** is the number of such comments.

**Why:** when a developer names two tools in one comment, they are almost always *comparing* them. So this network is the **competitive set as buyers see it**, which can differ from the one companies assume.

**Metrics:**
- **Weighted degree:** how often a tool is compared with *anything*, so its centrality in the market conversation.
- **Betweenness centrality:** how often a tool lies on the shortest path between two other tools, so whether it *bridges* groups of tools that are otherwise not compared.

> **Code:** Count every pair of tools that appear in the same comment -> weighted edge list (Source, Target, Weight). Show the 10 strongest pairs.

> **Code:** Build the network, draw it (thicker line = compared more often), and compute weighted degree and betweenness centrality for every tool.

**What the tool network shows:**
- **The strongest rivalry is Claude Code vs Codex (154 shared comments)**, twice the next pair. The market's main fight is between the two terminal agents.
- **Claude Code is the hub of the market.** It has the highest weighted degree (**512**), and every major tool is compared with it.
- **Cursor's strongest link is to Claude Code (60 comments)**, twice its link to Codex (31). **Developers are choosing between Cursor and Claude Code**, not between Cursor and other editors.
- **Betweenness:** Claude Code (0.058), **Copilot (0.058)** and **Cursor (0.044)** are the only real bridges, and every other tool is at 0.007 or below. Cursor and Copilot bridge the older *editor* tools (Windsurf, Zed, JetBrains) to the *agent* cluster. Cursor sits on the border between the editor world and the agent world.

### 7b. People network: who are the opinion leaders?
**What:** **nodes** are developers. An **edge** means one replied to the other, weighted by the number of replies.

**Why:** in online communities a small number of well-connected people shape what everyone else adopts. Finding them shows *whose* opinions spread, and which tools those people favour.

**Metrics:** **degree** shows who is most *active* in conversations. **Betweenness** shows who *bridges* separate conversations. **Communities** (greedy modularity) are groups of developers who mostly talk among themselves.

> **Code:** Turn the reply structure into a weighted edge list (who replied to whom, how often), drop self-replies, build the network and save it as .graphml (can be opened in Gephi for a richer picture).

> **Code:** Degree, weighted degree and betweenness for every developer; plot the 10 with the highest betweenness (the people who connect otherwise separate conversations).

> **Code:** For each top bridging developer: the tool they mention most and the average tone of their comments

> **Code:** Detect communities (groups who mostly reply to each other) and, for the 5 largest, show which tool dominates their conversation and the share of Cursor / Claude Code / Codex mentions.

**So what?**

**The people network:** **572 developers, 559 reply links, 87 communities.** There are almost as many links as people, so the network is sparse and tree-shaped. That is typical of "Ask HN" threads, where most people answer the question once and get a few replies. The conversation is many small discussions, held together by a few bridging people.

**The opinion leaders favour Claude Code, and none favours Cursor.** Of the 10 developers with the highest betweenness, **5 mention Claude Code most, 5 mention no tool, and none favours Cursor or Codex.** The most central developer (betweenness 0.197, 14 reply links) is a Claude Code user.

**Every large community is led by Claude Code.**

| Community | Members | Cursor % | Claude Code % | Codex % |
|---|---|---|---|---|
| 0 | 39 | 2.3 | 20.9 | 2.3 |
| 1 | 37 | **12.5** | **45.8** | 15.3 |
| 2 | 33 | 1.7 | 12.1 | 1.7 |
| 3 | 29 | 1.9 | 30.2 | 7.5 |
| 4 | 28 | 0.0 | 10.2 | 2.0 |

Cursor only registers in **community 1**, the group that is actively *comparing* tools (it also has the highest Codex share). Cursor's remaining audience is developers who are still shopping around, which is a segment it can still win.

**Implications for Cursor:**
1. Its real rival is **Claude Code**, not other editors. Positioning against Windsurf or Zed misses the actual decision.
2. Its **bridge position** between editors and agents is an asset to build on.
3. The opinion leaders are a short, identifiable list. A developer-relations programme can engage them directly at low cost.

## 8. Bringing it together: the positioning map
**What:** one chart that combines three of our measures for every tool:
- **x-axis: mindshare** (Step 2), how much the tool is talked about
- **y-axis: average sentiment** (Step 5, VADER), how positive the talk is. The dashed line is the average across tools.
- **bubble size: weighted degree** in the competitive network (Step 7a), how central the tool is in comparisons

**Why:** a positioning map is the standard strategy tool for showing where each competitor stands. Putting the social-media evidence on one chart turns seven separate analyses into one picture a decision-maker can read in ten seconds.

> **Code:** Merge the sentiment, network and mindshare measures into one table and draw the positioning map (dashed line = average sentiment across tools).

**Reading the map:**
- **Claude Code** sits far to the right (33.5% mindshare) with the biggest bubble but the *lowest* tone of the big tools. It is the heavily used, heavily criticised market leader.
- **Copilot, JetBrains and Aider** sit at the top left: very positive, almost no mindshare. Loved by a few users and ignored by the conversation.
- **Cursor** sits in the **weak quadrant**: low mindshare (6.1%) *and* below-average tone (0.457 vs the 0.484 average).

## Conclusion

| Question | Answer | Evidence |
|---|---|---|
| **Is Cursor losing mindshare?** | **Yes.** | 6.1% of comments vs 33.5% for Claude Code (Step 2). 24.2% of Cursor mentions talk about switching, the highest of the major tools (Step 2). Absent from NER's top 20 products (Step 4). |
| **To whom?** | **Claude Code.** | Cursor's strongest competitive link is to Claude Code (60 shared comments, Step 7a). All five largest communities and all tool-favouring opinion leaders lean towards Claude Code (Step 7b). |
| **Why?** | **The job changed, and price.** | The conversation moved to agents, planning and review: top words, nouns and both topic models (Steps 3, 4, 6). Cursor is described with "local", "subscription" and "month", not "good" (Step 4). Developers compare $20, $100 and $200 plans (Step 4). Cursor is used as one tool among several (Step 6). |
| **Which developers to keep?** | **Visual-IDE and local-model users, and active tool-shoppers.** | "local" is Cursor's top adjective (Step 4). Cursor bridges the editor and agent worlds (Step 7a). Its only meaningful share is in the tool-comparing community (Step 7b). |

## Recommendation for Cursor
1. **Reposition from "AI editor" to "the control room for coding agents".** Stop competing with Claude Code and Codex, and make Cursor the best place to *run, watch and review* them. Code review is a theme in every tool's conversation and no one owns it (Step 6).
2. **Fix the pricing story.** Make plans simple and usage limits predictable at the $20, $100 and $200 points developers compare.
3. **Defend the core:** developers who want a visual IDE and local models, the segment where Cursor still has a distinct identity.
4. **Win the opinion leaders:** the bridging developers found in Step 7b are a short list for a developer-relations programme.
5. **Measure it:** re-run this notebook every quarter on new HN threads, and track Cursor's mindshare, switching share and tone as KPIs.

## Limitations
- **Sample:** HN users are senior, opinionated and mostly US-based developers, not all developers. The threads lean towards agent setups, which favours agent tools.
- **Ambiguity:** "cursor" can also mean the text cursor, and spaCy's small model mislabels some tech terms.
- **Sentiment labels:** with no human labels, the Decision Tree was trained on VADER's confident cases. Neither the plain nor the balanced tree beat the naive baseline, so conclusions rely on VADER. Hand-labelling a few hundred comments would be the next improvement.
- **Snapshot:** 1,503 comments from late 2026 show a position, not a trend. Repeating the analysis over time would show the trend.
