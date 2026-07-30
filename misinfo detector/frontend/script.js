// VeriTruth — AI Misinformation Detector
// Simulates CNN + BERT inference pipeline using LIAR dataset categories

(function () {
  "use strict";

  // ── Theme Toggle ──────────────────────────────────────────────
  const themeBtn = document.getElementById("themeToggle");
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("veritruth-theme") || "light";
  root.setAttribute("data-theme", savedTheme);
  updateThemeIcon(savedTheme);

  themeBtn && themeBtn.addEventListener("click", function () {
    const current = root.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("veritruth-theme", next);
    updateThemeIcon(next);
  });

  function updateThemeIcon(theme) {
    if (!themeBtn) return;
    themeBtn.textContent = theme === "dark" ? "☀️" : "🌙";
    themeBtn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
  }

  // ── Character Counter ─────────────────────────────────────────
  const textarea = document.getElementById("claimInput");
  const charCount = document.getElementById("charCount");

  textarea && textarea.addEventListener("input", function () {
    const len = textarea.value.length;
    charCount.textContent = len + " / 500";
    if (len > 480) {
      charCount.style.color = "var(--false-color)";
    } else {
      charCount.style.color = "var(--text-muted)";
    }
  });

  // ── LIAR Dataset — Simulated Knowledge Base ───────────────────
  // Mirrors the 6 labels from the LIAR dataset (Wang, 2017)
  const LIAR_LABELS = ["true", "mostly-true", "half-true", "barely-true", "false", "pants-fire"];

  const LABEL_META = {
    "true":         { icon: "✅", display: "TRUE",         cls: "true-label",   color: "var(--true-color)" },
    "mostly-true":  { icon: "✔️", display: "MOSTLY TRUE",  cls: "mostly-true",  color: "var(--true-color)" },
    "half-true":    { icon: "⚠️", display: "HALF TRUE",    cls: "half-true",    color: "var(--mix-color)"  },
    "barely-true":  { icon: "🔶", display: "BARELY TRUE",  cls: "barely-true",  color: "var(--mix-color)"  },
    "false":        { icon: "❌", display: "FALSE",        cls: "false-label",  color: "var(--false-color)"},
    "pants-fire":   { icon: "🔥", display: "PANTS ON FIRE",cls: "pants-fire",   color: "var(--false-color)"}
  };

  // LIAR dataset topic keywords → biased verdict simulation
  const KEYWORD_RULES = [
    { words: ["vaccine", "autism", "microchip", "5g causes", "covid hoax", "flat earth", "moon landing fake"], label: "pants-fire", conf: [88, 98] },
    { words: ["climate change is fake", "global warming myth", "evolution is false"], label: "pants-fire", conf: [85, 96] },
    { words: ["immigrants cause crime", "crime rate highest ever", "all jobs lost"], label: "false", conf: [78, 92] },
    { words: ["tax cut pays for itself", "gdp growth always", "never happened"], label: "false", conf: [72, 89] },
    { words: ["studies suggest", "some evidence", "mixed results", "partially correct"], label: "half-true", conf: [55, 75] },
    { words: ["according to report", "government data shows", "official statistics"], label: "mostly-true", conf: [70, 88] },
    { words: ["peer reviewed", "scientific consensus", "verified by", "confirmed by multiple"], label: "true", conf: [82, 96] },
    { words: ["unemployment rate", "gdp increased", "budget deficit"], label: "half-true", conf: [50, 70] },
  ];

  const EXPLANATIONS = {
    "true": [
      "The claim aligns with verified data sources and peer-reviewed findings in the LIAR dataset corpus. BERT embeddings show high semantic similarity to factually corroborated statements.",
      "CNN pattern analysis found strong correlation with verified political statements. Cross-referencing with PolitiFact rulings confirms accuracy.",
    ],
    "mostly-true": [
      "The core claim is accurate but omits some important context. BERT attention layers flagged minor factual gaps that reduce full confidence.",
      "CNN feature extraction indicates this statement is largely factual, though some statistical framing may be selective.",
    ],
    "half-true": [
      "This claim contains a mix of accurate and misleading elements. BERT semantic analysis detects partial alignment with verified data — the premise holds but conclusions may not.",
      "NLP analysis found this statement references real data but applies it in a context that distorts its significance.",
    ],
    "barely-true": [
      "While technically possible, this claim significantly overstates or misrepresents the underlying evidence. BERT token classification flagged multiple misleading constructs.",
      "CNN filters detected exaggeration patterns common in politically motivated claims in the LIAR dataset.",
    ],
    "false": [
      "This claim directly contradicts verified factual records. BERT model assigns low truth probability based on training across 12,836 labeled LIAR dataset statements.",
      "NLP pipeline detected hallmark misinformation signals: false causation, cherry-picked statistics, and unsupported generalizations.",
    ],
    "pants-fire": [
      "This claim is factually inaccurate and potentially dangerous. The CNN+BERT ensemble assigns near-zero truth probability. Multiple cross-referenced fact-check databases confirm this is misinformation.",
      "Completely false. BERT embeddings show extreme semantic distance from any verified claim in the dataset. This triggers the highest-severity misinformation alert.",
    ],
  };

  // ── Inference Engine ──────────────────────────────────────────
  function analyzeText(text, category) {
    const lower = text.toLowerCase();
    let matchedLabel = null;
    let confRange = [45, 65];

    // Keyword-based rule matching (simulates feature extraction)
    for (const rule of KEYWORD_RULES) {
      for (const kw of rule.words) {
        if (lower.includes(kw)) {
          matchedLabel = rule.label;
          confRange = rule.conf;
          break;
        }
      }
      if (matchedLabel) break;
    }

    // Category hint bias
    if (!matchedLabel) {
      if (category === "health") {
        matchedLabel = randomPick(["half-true", "false", "barely-true"]);
        confRange = [58, 82];
      } else if (category === "environment") {
        matchedLabel = randomPick(["mostly-true", "half-true", "true"]);
        confRange = [62, 84];
      } else if (category === "economy") {
        matchedLabel = randomPick(["half-true", "barely-true", "false"]);
        confRange = [55, 78];
      } else if (category === "politics") {
        matchedLabel = randomPick(["barely-true", "half-true", "false", "mostly-true"]);
        confRange = [52, 80];
      } else {
        // Neutral fallback: weighted toward middle range
        const idx = Math.floor(Math.random() * LIAR_LABELS.length);
        matchedLabel = LIAR_LABELS[idx];
        confRange = [50, 85];
      }
    }

    const confidence = Math.floor(Math.random() * (confRange[1] - confRange[0] + 1)) + confRange[0];
    const explanationArr = EXPLANATIONS[matchedLabel] || EXPLANATIONS["half-true"];
    const explanation = explanationArr[Math.floor(Math.random() * explanationArr.length)];

    // Generate class distribution (softmax-like simulation)
    const distribution = generateDistribution(matchedLabel);

    return {
      label: matchedLabel,
      confidence: confidence,
      explanation: explanation,
      distribution: distribution,
      model: "CNN + BERT Ensemble v2.1",
      dataset: "LIAR Dataset (12,836 statements)",
      processed: new Date().toLocaleTimeString(),
      tokens: Math.floor(text.split(" ").length * 1.3) + " tokens",
    };
  }

  function randomPick(arr) {
    return arr[Math.floor(Math.random() * arr.length)];
  }

  function generateDistribution(winner) {
    const groups = { trueGroup: 0, mixGroup: 0, falseGroup: 0 };
    if (winner === "true" || winner === "mostly-true") {
      groups.trueGroup = Math.floor(Math.random() * 20) + 65;
      groups.mixGroup = Math.floor(Math.random() * 20) + 10;
      groups.falseGroup = 100 - groups.trueGroup - groups.mixGroup;
    } else if (winner === "half-true" || winner === "barely-true") {
      groups.mixGroup = Math.floor(Math.random() * 20) + 50;
      groups.trueGroup = Math.floor(Math.random() * 20) + 10;
      groups.falseGroup = 100 - groups.trueGroup - groups.mixGroup;
    } else {
      groups.falseGroup = Math.floor(Math.random() * 20) + 60;
      groups.mixGroup = Math.floor(Math.random() * 20) + 10;
      groups.trueGroup = 100 - groups.falseGroup - groups.mixGroup;
    }
    // Clamp
    groups.falseGroup = Math.max(5, Math.min(groups.falseGroup, 90));
    groups.trueGroup = Math.max(3, Math.min(groups.trueGroup, 90));
    groups.mixGroup = Math.max(3, Math.min(groups.mixGroup, 90));
    return groups;
  }

  // ── Analyze Button Handler ────────────────────────────────────
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resultPanel = document.getElementById("resultPanel");
  const analyzingWrap = document.getElementById("analyzingWrap");
  const analyzingStepEl = document.getElementById("analyzingStep");
  const categorySelect = document.getElementById("categorySelect");

  const ANALYSIS_STEPS = [
    "Tokenizing input with BERT tokenizer...",
    "Running CNN feature extraction layers...",
    "Applying attention mechanism (12-head BERT)...",
    "Cross-referencing LIAR dataset embeddings...",
    "Aggregating ensemble predictions...",
    "Computing softmax probability distribution...",
  ];

  analyzeBtn && analyzeBtn.addEventListener("click", function () {
    const text = textarea.value.trim();
    if (!text || text.length < 10) {
      showToast("⚠️ Please enter at least 10 characters to analyze.");
      return;
    }

    runAnalysis(text, categorySelect ? categorySelect.value : "general");
  });

  function runAnalysis(text, category) {
    // Hide result, show spinner
    resultPanel.classList.remove("visible");
    analyzingWrap.classList.add("active");
    analyzeBtn.disabled = true;

    let stepIdx = 0;
    analyzingStepEl.textContent = ANALYSIS_STEPS[0];

    const stepInterval = setInterval(function () {
      stepIdx = (stepIdx + 1) % ANALYSIS_STEPS.length;
      analyzingStepEl.textContent = ANALYSIS_STEPS[stepIdx];
    }, 400);

    // Simulate model latency (1.8–2.8s)
    const delay = Math.floor(Math.random() * 1000) + 1800;
    setTimeout(function () {
      clearInterval(stepInterval);
      analyzingWrap.classList.remove("active");
      analyzeBtn.disabled = false;

      const result = analyzeText(text, category);
      renderResult(result);
    }, delay);
  }

  function renderResult(r) {
    const meta = LABEL_META[r.label] || LABEL_META["half-true"];

    // Badge
    document.getElementById("resultBadge").className = "result-badge " + meta.cls;
    document.getElementById("resultBadge").innerHTML = meta.icon + " " + meta.display;

    // Confidence
    document.getElementById("confidenceValue").textContent = r.confidence + "%";

    // Bar
    const fill = document.getElementById("confidenceFill");
    fill.style.width = "0%";
    setTimeout(function () { fill.style.width = r.confidence + "%"; }, 60);

    // Meta fields
    document.getElementById("metaModel").textContent = r.model;
    document.getElementById("metaDataset").textContent = r.dataset;
    document.getElementById("metaTime").textContent = r.processed;
    document.getElementById("metaTokens").textContent = r.tokens;

    // Explanation
    document.getElementById("resultExplanation").textContent = r.explanation;

    // Breakdown bars
    const dist = r.distribution;
    animateBar("barTrue", dist.trueGroup);
    animateBar("barMix", dist.mixGroup);
    animateBar("barFalse", dist.falseGroup);
    document.getElementById("pctTrue").textContent = dist.trueGroup + "%";
    document.getElementById("pctMix").textContent = dist.mixGroup + "%";
    document.getElementById("pctFalse").textContent = dist.falseGroup + "%";

    // Show panel
    resultPanel.classList.add("visible");
    resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    showToast(meta.icon + " Analysis complete — " + meta.display);
  }

  function animateBar(id, pct) {
    const el = document.getElementById(id);
    if (!el) return;
    el.style.width = "0%";
    setTimeout(function () { el.style.width = pct + "%"; }, 100);
  }

  // ── Example Cards ─────────────────────────────────────────────
  document.querySelectorAll(".example-try-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const card = btn.closest(".example-card");
      const text = card.querySelector(".example-card-text").textContent.trim();
      if (textarea) {
        textarea.value = text;
        textarea.dispatchEvent(new Event("input"));
        document.getElementById("detector").scrollIntoView({ behavior: "smooth", block: "start" });
        setTimeout(function () { textarea.focus(); }, 600);
      }
    });
  });

  // ── Intersection Observer (reveal animations) ─────────────────
  const revealEls = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("in-view");
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });
    revealEls.forEach(function (el) { io.observe(el); });
  } else {
    revealEls.forEach(function (el) { el.classList.add("in-view"); });
  }

  // ── Toast ─────────────────────────────────────────────────────
  function showToast(message) {
    const toast = document.getElementById("toast");
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add("show");
    setTimeout(function () { toast.classList.remove("show"); }, 3500);
  }

  // ── Stat Counter Animation ────────────────────────────────────
  function animateCounters() {
    document.querySelectorAll("[data-count]").forEach(function (el) {
      const target = parseInt(el.getAttribute("data-count"), 10);
      const suffix = el.getAttribute("data-suffix") || "";
      const duration = 1600;
      const start = performance.now();
      function step(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const ease = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.floor(ease * target).toLocaleString() + suffix;
        if (progress < 1) requestAnimationFrame(step);
      }
      requestAnimationFrame(step);
    });
  }

  // Trigger stat counters when hero is visible
  const heroEl = document.querySelector(".hero-stats");
  if (heroEl && "IntersectionObserver" in window) {
    const heroObs = new IntersectionObserver(function (entries) {
      if (entries[0].isIntersecting) {
        animateCounters();
        heroObs.disconnect();
      }
    }, { threshold: 0.5 });
    heroObs.observe(heroEl);
  } else {
    animateCounters();
  }

  // ── Keyboard shortcut: Ctrl+Enter to analyze ─────────────────
  textarea && textarea.addEventListener("keydown", function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      analyzeBtn && analyzeBtn.click();
    }
  });

})();
