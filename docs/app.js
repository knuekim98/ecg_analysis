(() => {
  "use strict";

  const { classes, cutoffs, leads, samples } = window.ECG_DEMO;
  const names = { CD: "Conduction disturbance", HYP: "Hypertrophy", MI: "Myocardial infarction", NORM: "Normal ECG", STTC: "ST/T change" };
  const shortNames = { CD: "Conduction", HYP: "Hypertrophy", MI: "Infarction", NORM: "Normal ECG", STTC: "ST/T change" };
  const beatPath = ["QRS crop", "Conv 1", "Conv 2", "Conv 3", "Embedding", "Attention", "Sigmoid"];
  const models = {
    ema: { title: "EMA Beat Model", short: "EMA Beat", note: "100 Hz · EMA weights", stages: beatPath,
      color: [34, 89, 161], conv: [[7, 1, 3], [5, 2, 2], [5, 2, 2]] },
    grid: { title: "Grid Beat Model", short: "Grid Beat", note: "250 Hz · Resampled", stages: ["250 Hz crop", ...beatPath.slice(1)],
      color: [17, 104, 97], conv: [[17, 1, 8], [13, 5, 6], [5, 2, 2]] },
    bigru: { title: "CNN–BiGRU", short: "CNN–BiGRU", note: "Full waveform · No QRS input",
      stages: ["Full signal", "Conv 1", "Conv 2", "Conv 3", "BiGRU", "Mean + max", "MLP + σ"],
      color: [105, 69, 144], conv: [[7, 2, 3], [5, 2, 2], [5, 2, 2]] },
  };
  const modelKeys = Object.keys(models);
  const keys = ["signal", "route", "conv1", "conv2", "conv3", "encode", "pool", "score", "ensemble"];
  const labels = ["Recording input", "Route the signal", "Convolution 1", "Convolution 2", "Convolution 3",
    "Encode features", "Pool features", "Model predictions", "Ensemble output"];
  const lastStep = keys.length - 1;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const $ = (id) => document.getElementById(id);
  const percent = (value) => `${(value * 100).toFixed(1)}%`;
  const waveform = $("waveform");
  const features = $("features");
  const progress = $("progress");
  const play = $("play");
  const resultNodes = [];
  const sampleNodes = [];
  const branchNodes = {};

  let sample = samples[0];
  let step = 0;
  let activeModel = "ema";
  let selectedClass = 0;
  let timer = null;
  let average;

  function decodeSignal(encoded) {
    const view = new DataView(Uint8Array.from(atob(encoded), (byte) => byte.charCodeAt(0)).buffer);
    return leads.map((_, lead) => Float32Array.from({ length: 1000 }, (_, time) =>
      view.getInt16((lead * 1000 + time) * 2, true) / 1000));
  }

  function canvasContext(canvas) {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return null;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    return { ctx, width, height };
  }

  function drawLine(ctx, wave, x, y, width, scale, limit) {
    ctx.beginPath();
    for (let index = 0; index < wave.length; index++) {
      const point = x + index / (wave.length - 1) * width;
      const amplitude = Math.max(-limit, Math.min(limit, wave[index] * scale));
      if (index === 0) ctx.moveTo(point, y - amplitude);
      else ctx.lineTo(point, y - amplitude);
    }
    ctx.stroke();
  }

  function drawPreview(canvas, wave, color) {
    const size = canvasContext(canvas);
    if (!size) return;
    const { ctx, width, height } = size;
    const max = Math.max(0.1, ...wave.map(Math.abs));
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.1;
    drawLine(ctx, wave, 1, height * .5, width - 2, height * .46 / max, height * .48);
  }

  function drawWaveform() {
    const size = canvasContext(waveform);
    if (!size) return;
    const { ctx, width, height } = size;
    const left = 27;
    const top = 5;
    const span = width - left - 12;
    const row = (height - top - 19) / leads.length;
    const chartBottom = top + row * leads.length;
    const x = (time) => left + span * time / 1000;

    ctx.fillStyle = "#0a211d";
    ctx.fillRect(0, 0, width, height);
    for (let index = 0; index <= 50; index++) {
      const position = x(index * 20);
      ctx.strokeStyle = index % 5 === 0 ? "#285047" : "#183831";
      ctx.lineWidth = 0.55;
      ctx.beginPath(); ctx.moveTo(position, top); ctx.lineTo(position, chartBottom); ctx.stroke();
    }

    const crop = sample.qrs[sample.beat];
    if (step === 1 && activeModel !== "bigru") {
      ctx.fillStyle = "#f4c77f23";
      ctx.fillRect(x(crop - 30), top, x(crop + 50) - x(crop - 30), chartBottom - top);
    }
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = "#e6b86a82";
    ctx.lineWidth = .7;
    for (const peak of sample.qrs) {
      ctx.beginPath(); ctx.moveTo(x(peak), top); ctx.lineTo(x(peak), chartBottom); ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.font = "9px ui-monospace, Consolas, monospace";
    ctx.textBaseline = "middle";
    const scale = row * .41 / sample.displayPeak;
    leads.forEach((lead, index) => {
      const y = top + (index + .5) * row;
      ctx.strokeStyle = "#285047";
      ctx.lineWidth = .55;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + span, y); ctx.stroke();
      ctx.fillStyle = "#b3ccbf";
      ctx.fillText(lead.replace(/^A([V][RLF])$/, "a$1"), 4, y);
      ctx.strokeStyle = index === 1 ? "#c6ffdf" : "#83d7b7";
      ctx.lineWidth = index === 1 ? 1.08 : .82;
      drawLine(ctx, sample.waves[index], left, y, span, scale, row * .46);
    });
    ctx.fillStyle = "#b3ccbf";
    ctx.textAlign = "center";
    for (const tick of [0, 2, 4, 6, 8, 10]) ctx.fillText(tick === 10 ? "10 s" : `${tick}`, x(tick * 100), chartBottom + 9);
  }

  function scoreMatrix(values) {
    return { shape: [5], rows: 1, cols: 5, cells: values.map((p) => p * 100) };
  }

  function paintMatrix(canvas, matrix, color, detailed = false) {
    const size = canvasContext(canvas);
    if (!size) return;
    const { ctx, width, height } = size;
    const { rows, cols, cells } = matrix;
    const base = [233, 239, 234];
    const cellWidth = width / cols;
    const cellHeight = height / rows;
    const gap = detailed && cols <= 10 ? 1 : 0;
    cells.forEach((value, index) => {
      const target = value >= 0 ? color : [143, 65, 35];
      const strength = Math.abs(value / 100) ** .62;
      const rgb = base.map((channel, i) => Math.round(channel + (target[i] - channel) * strength));
      ctx.fillStyle = `rgb(${rgb.join(",")})`;
      ctx.fillRect(index % cols * cellWidth, Math.floor(index / cols) * cellHeight,
        cellWidth + .1 - gap, cellHeight + .1 - gap);
    });
  }

  function memberMatrix(arm, index) {
    const member = sample.members[arm];
    return index === 7 ? scoreMatrix(member.probabilities) : member.layers[keys[index]];
  }

  function setup() {
    for (const recording of samples) {
      recording.waves = decodeSignal(recording.signal);
      const amplitudes = recording.waves.flatMap((lead) => Array.from(lead, Math.abs)).sort((a, b) => a - b);
      recording.displayPeak = Math.max(.25, amplitudes[Math.floor(.99 * amplitudes.length)]);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      const codes = recording.labels.join(" + ");
      const name = recording.labels.length === 1 ? shortNames[recording.labels[0]] : "Multi-label ECG";
      button.innerHTML = `<span><span class="sample-code">${codes}</span><span class="sample-name">${name}</span></span><canvas class="spark" aria-hidden="true"></canvas>`;
      button.setAttribute("aria-label", `${recording.labels.map((code) => names[code]).join(" + ")}, record ${recording.id}`);
      button.addEventListener("click", () => selectRecord(recording, !reducedMotion.matches));
      $("sample-list").append(button);
      sampleNodes.push({ button, recording, spark: button.querySelector("canvas") });
    }

    for (const [arm, model] of Object.entries(models)) {
      const branch = document.createElement("section");
      branch.className = "branch";
      branch.dataset.model = arm;
      branch.innerHTML = `<div class="branch-heading"><h3>${model.title}</h3><span>${model.note}</span></div><div class="layer-scroll"><div class="layer-grid"></div></div>`;
      const scroll = branch.querySelector(".layer-scroll");
      const grid = branch.querySelector(".layer-grid");
      const layers = model.stages.map((name, offset) => {
        const index = offset + 1;
        const button = document.createElement("button");
        button.type = "button";
        button.className = "layer";
        button.innerHTML = `<span class="layer-name">${name}</span><canvas class="tile" aria-hidden="true"></canvas><span class="shape"></span>`;
        button.setAttribute("aria-label", `${model.title}, ${name}`);
        button.addEventListener("click", () => {
          stop();
          activeModel = arm;
          setStep(index);
        });
        grid.append(button);
        return { button, tile: button.querySelector("canvas"), shape: button.querySelector(".shape"), index };
      });
      $("branches").append(branch);
      branchNodes[arm] = { layers, scroll };
    }

    for (const [index, code] of classes.entries()) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "result";
      button.innerHTML = `<span class="result-top"><span class="result-code">${code}</span><span class="result-value">—</span></span><span class="result-name">${names[code]}</span><span class="bar"><i></i></span>`;
      button.addEventListener("click", () => { selectedClass = index; renderResults(); });
      $("results").append(button);
      resultNodes.push({ button, value: button.querySelector(".result-value"), bar: button.querySelector("i") });
    }
  }

  function selectRecord(recording, run) {
    stop();
    sample = recording;
    activeModel = "ema";
    average = classes.map((_, index) => modelKeys.reduce((sum, arm) =>
      sum + sample.members[arm].probabilities[index], 0) / modelKeys.length);
    selectedClass = average.indexOf(Math.max(...average));
    sampleNodes.forEach(({ button, recording }) => button.setAttribute("aria-pressed", recording === sample));
    $("record-id").textContent = `Record ${sample.id}`;
    $("truth-label").textContent = sample.labels.join(" + ");
    $("beats").textContent = `${sample.qrs.length} usable QRS centers`;
    waveform.setAttribute("aria-label", `Record ${sample.id}, 12 leads over 10 seconds with ${sample.qrs.length} QRS centers`);
    for (const [arm, { layers, scroll }] of Object.entries(branchNodes)) {
      scroll.scrollLeft = 0;
      layers.forEach(({ index, shape }) => { shape.textContent = memberMatrix(arm, index).shape.join(" × "); });
    }
    setStep(0);
    drawThumbnails();
    if (run) start();
  }

  function drawThumbnails() {
    sampleNodes.forEach(({ recording, spark }) => drawPreview(spark, recording.waves[1], recording === sample ? "#17644f" : "#6c9386"));
    for (const [arm, { layers }] of Object.entries(branchNodes)) {
      layers.forEach(({ index, tile }) => paintMatrix(tile, memberMatrix(arm, index), models[arm].color));
    }
  }

  function layerDetails() {
    const arm = activeModel;
    const model = models[arm];
    const beat = arm !== "bigru";
    if (step === 1) {
      if (!beat) return "The 12-lead waveform enters the CNN directly after training RMS scaling.";
      const input = arm === "grid" ? "The 100 Hz signal is resampled to 250 Hz. " : "";
      return `${input}Each crop covers 300 ms before and 500 ms after a detected QRS center.`;
    }
    if (step >= 2 && step <= 4) {
      const [kernel, stride, pad] = model.conv[step - 2];
      return `Conv1d with kernel ${kernel}, stride ${stride}, and padding ${pad}, followed by BatchNorm and GELU. ${beat ? "One encoder is shared across all beats." : "The filters process the full record."}`;
    }
    if (step === 5) return beat ? "Each 64 × 20 feature map is flattened, then projected to 128 features with a linear layer and GELU."
      : "The 125-step sequence passes through a GRU in both directions, with 64 hidden units per direction.";
    if (step === 6) return beat ? "Parallel tanh and sigmoid gates score each beat. A masked softmax gives each class its own weights across beats."
      : "Mean and max pooling each summarize the 125 time steps. Concatenation gives a 256-feature vector.";
    return beat ? "One linear readout per class maps its pooled 128 features to a logit. Sigmoid gives five independent probabilities."
      : "A 256 → 128 → 5 MLP with GELU maps the pooled vector to logits. Sigmoid converts those logits to probabilities.";
  }

  function drawInspector() {
    const model = models[activeModel];
    const title = $("layer-title");
    const path = $("layer-path");
    const details = $("layer-details");
    const caption = $("feature-caption");
    if (step === 0) {
      path.textContent = "INPUT";
      title.textContent = "12-lead waveform";
      details.textContent = "All three paths start from this recording. The two beat models also use the QRS centers.";
      caption.textContent = "Lead II · complete 10-second trace";
      features.setAttribute("aria-label", caption.textContent);
      drawPreview(features, sample.waves[1], "#17644f");
      return;
    }
    if (step === lastStep) {
      path.textContent = "ENSEMBLE";
      title.textContent = "Five independent probabilities";
      details.textContent = "Each class averages the three model means and applies its own cutoff. Several labels can be positive for the same ECG.";
      caption.textContent = classes.join(" · ");
      features.setAttribute("aria-label", classes.map((code, index) => `${code} ${percent(average[index])}`).join(", "));
      paintMatrix(features, scoreMatrix(average), [23, 100, 79], true);
      return;
    }
    const matrix = memberMatrix(activeModel, step);
    path.textContent = model.title;
    title.textContent = `${model.stages[step - 1]} · ${matrix.shape.join(" × ")}`;
    details.textContent = layerDetails();
    if (step === 7) caption.textContent = `Mean over 3 seeds · ${classes.join(" · ")}`;
    else if (step === 6) caption.textContent = activeModel === "bigru" ? "Rows: time mean, time max · columns: features"
      : `Rows: beats · columns: ${classes.join(" · ")}`;
    else if (activeModel !== "bigru" && step <= 4) caption.textContent = `Beat ${sample.beat + 1} of ${sample.qrs.length} · rows: ${step === 1 ? "leads" : "channels"}`;
    else if (step === 5 && activeModel !== "bigru") caption.textContent = "Rows: beats · columns: features";
    else caption.textContent = `Rows: ${step === 1 ? "leads" : "channels"} · columns: time`;
    features.setAttribute("aria-label", `${model.title}, ${title.textContent}. ${caption.textContent}`);
    paintMatrix(features, matrix, model.color, true);
  }

  function renderResults() {
    const finished = step === lastStep;
    $("merge").dataset.state = finished ? "active" : "idle";
    const positive = average.map((score, index) => score >= cutoffs[index]);
    const predictedLabels = classes.filter((_, index) => positive[index]);
    $("predicted-labels").textContent = finished ? predictedLabels.join(" + ") || "None" : "—";
    resultNodes.forEach(({ button, value, bar }, index) => {
      button.disabled = !finished;
      button.dataset.positive = finished && positive[index];
      button.setAttribute("aria-pressed", finished && index === selectedClass);
      value.textContent = finished ? percent(average[index]) : "—";
      bar.style.width = finished ? `${average[index] * 100}%` : "0%";
    });
    $("output-status").textContent = finished ? "Class-specific cutoffs fitted on fold 9. Select a class for its model scores." : "Probabilities appear at the final step.";
    const members = $("contributors");
    members.hidden = !finished;
    if (finished) {
      const values = modelKeys.map((arm) => `<dt>${models[arm].short}</dt><dd>${percent(sample.members[arm].probabilities[selectedClass])}</dd>`);
      members.innerHTML = `<strong>${classes[selectedClass]} · three model means</strong><p>Cutoff ${percent(cutoffs[selectedClass])}</p><dl>${values.join("")}</dl>`;
    }
  }

  function setStep(index, follow = false) {
    step = Math.max(0, Math.min(index, lastStep));
    progress.value = step;
    progress.setAttribute("aria-valuetext", labels[step]);
    $("stage-name").textContent = labels[step];
    $("stage-count").textContent = `${String(step + 1).padStart(2, "0")} / 09`;
    $("back").disabled = step === 0;
    $("next").disabled = step === lastStep;
    for (const [arm, { layers, scroll }] of Object.entries(branchNodes)) {
      layers.forEach(({ button, index }) => {
        button.dataset.state = index === step ? "active" : index < step ? "passed" : "future";
        button.setAttribute("aria-pressed", index === step && arm === activeModel);
      });
      if (follow && step >= 1 && step <= 7) {
        const current = layers[step - 1].button.getBoundingClientRect();
        const viewport = scroll.getBoundingClientRect();
        const delta = current.left < viewport.left ? current.left - viewport.left - 3
          : Math.max(0, current.right - viewport.right + 3);
        if (delta) scroll.scrollBy({ left: delta, behavior: reducedMotion.matches ? "auto" : "smooth" });
      }
    }
    drawWaveform();
    drawInspector();
    renderResults();
    paintControls();
  }

  function paintControls() {
    $("play-icon").textContent = timer ? "Ⅱ" : step === lastStep ? "↻" : "▶";
    $("play-label").textContent = timer ? "Pause" : step === lastStep ? "Replay" : "Run trace";
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    paintControls();
  }

  function start() {
    if (step === lastStep) {
      Object.values(branchNodes).forEach(({ scroll }) => { scroll.scrollLeft = 0; });
      setStep(0);
    }
    timer = setInterval(() => {
      setStep(step + 1, true);
      if (step === lastStep) stop();
    }, 660);
    paintControls();
  }

  setup();
  selectRecord(samples[0], false);
  play.addEventListener("click", () => timer ? stop() : start());
  $("back").addEventListener("click", () => { stop(); setStep(step - 1, true); });
  $("next").addEventListener("click", () => { stop(); setStep(step + 1, true); });
  progress.addEventListener("input", () => { stop(); setStep(Number(progress.value), true); });
  $("skip").addEventListener("click", () => {
    stop();
    setStep(lastStep);
    $("output-title").closest("section").scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
  });

  const resize = new ResizeObserver(() => { drawThumbnails(); drawWaveform(); drawInspector(); });
  resize.observe($("sample-list"));
  resize.observe($("branches"));
  resize.observe(waveform);
})();
