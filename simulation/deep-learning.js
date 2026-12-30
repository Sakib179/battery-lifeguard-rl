"use strict";

(() => {
  const {get, select, rows, tabs, format} = study;
  const measured = "#73e0c8";
  const predicted = "#c6b7fa";
  const recorded = "#ffc598";
  const later = "#9aacc2";
  const muted = "#a9bbcd";
  const ensemble = "Charge + differential ensemble";
  const v4 = "hybrid_soh_pct";
  const latest = "Notebook 36 · XJTU memory";
  const attention = "Notebook 29 · Attention";
  const names = cell => cell.replace(/^XJTU_/, "").replace("_battery-", " battery-");
  const cycles = value => format(value) + " cycles";
  const percentage = value => format(value) + "%";
  const pp = value => format(value) + " pp";
  const set = (id, value) => { get(id).textContent = value; };
  const batchColors = {"2C": "#73e0c8", "3C": "#c6b7fa", "R2.5": "#ffc598", "R3": "#7ec4ff", "RW": "#f49ac2"};

  function chart(id) {
    const canvas = get(id);
    let model;
    let layout;
    function draw() {
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!model || !width || !height) return;
      const scale = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      const ctx = canvas.getContext("2d");
      ctx.scale(scale, scale);
      const left = 52, right = width - 20, top = 18, bottom = height - 42;
      const {
        series = [], xRange, yRange, horizontal = [], markers = [],
        bands = [], verticalBands = [], scatter = [], diagonal = false,
        xLabel = "Cycle", yLabel = "SOH (%)", precision = 0, xPrecision = 0
      } = model;
      const xSpan = Math.max(1e-9, xRange[1] - xRange[0]);
      const ySpan = Math.max(1e-9, yRange[1] - yRange[0]);
      const x = value => left + (value - xRange[0]) / xSpan * (right - left);
      const y = value => bottom - (value - yRange[0]) / ySpan * (bottom - top);
      layout = {left, right, top, bottom, xRange, yRange, xSpan, ySpan};
      const tickRows = 4, columns = width < 460 ? 3 : 6;
      ctx.font = "12px system-ui";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= tickRows; i++) {
        const value = yRange[0] + i * ySpan / tickRows;
        ctx.strokeStyle = "#2a3a4b";
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
        ctx.fillStyle = muted;
        ctx.fillText(format(value, precision), left - 7, y(value));
      }
      ctx.textAlign = "center";
      for (let i = 0; i <= columns; i++) {
        const value = xRange[0] + i * xSpan / columns;
        ctx.fillText(xPrecision ? format(value, xPrecision) : Math.round(value), x(value), bottom + 12);
      }
      ctx.fillText(xLabel, (left + right) / 2, height - 11);
      ctx.save();
      ctx.translate(11, (top + bottom) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
      ctx.save();
      ctx.beginPath();
      ctx.rect(left - 2, top - 2, right - left + 4, bottom - top + 4);
      ctx.clip();
      for (const vb of verticalBands) {
        ctx.fillStyle = vb.color || predicted;
        ctx.globalAlpha = vb.alpha ?? 0.16;
        const x0 = x(vb.x0), x1 = x(vb.x1);
        ctx.fillRect(Math.min(x0, x1), top, Math.max(1, Math.abs(x1 - x0)), bottom - top);
      }
      for (const band of bands) {
        if (!band.points || band.points.length < 2) continue;
        ctx.fillStyle = band.color || predicted;
        ctx.globalAlpha = band.alpha ?? 0.16;
        ctx.beginPath();
        band.points.forEach(([px, , hi], i) => {
          if (i === 0) ctx.moveTo(x(px), y(hi));
          else ctx.lineTo(x(px), y(hi));
        });
        for (let i = band.points.length - 1; i >= 0; i--) {
          const [px, lo] = band.points[i];
          ctx.lineTo(x(px), y(lo));
        }
        ctx.closePath();
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      horizontal.forEach(value => {
        ctx.strokeStyle = "#66788a";
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
      });
      if (diagonal) {
        const dMin = Math.max(xRange[0], yRange[0]);
        const dMax = Math.min(xRange[1], yRange[1]);
        if (dMax > dMin) {
          ctx.strokeStyle = "#66788a";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(x(dMin), y(dMin));
          ctx.lineTo(x(dMax), y(dMax));
          ctx.stroke();
        }
      }
      for (const line of series) {
        if (!line.points.length) continue;
        ctx.strokeStyle = ctx.fillStyle = line.color;
        ctx.lineWidth = line.thin ? 1.35 : 2;
        ctx.setLineDash(line.dash || []);
        ctx.globalAlpha = line.alpha ?? 1;
        ctx.beginPath();
        line.points.forEach(([px, py], i) => {
          if (i === 0) ctx.moveTo(x(px), y(py));
          else ctx.lineTo(x(px), y(py));
        });
        ctx.stroke();
        if (line.points.length === 1) {
          ctx.beginPath();
          ctx.arc(x(line.points[0][0]), y(line.points[0][1]), 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.setLineDash([]);
      for (const pt of scatter) {
        const px = x(pt.x), py = y(pt.y);
        if (Number.isFinite(pt.errLo) && Number.isFinite(pt.errHi)) {
          ctx.strokeStyle = pt.color;
          ctx.lineWidth = 2;
          ctx.globalAlpha = 0.9;
          ctx.beginPath();
          ctx.moveTo(px, y(pt.errLo));
          ctx.lineTo(px, y(pt.errHi));
          ctx.moveTo(px - 4, y(pt.errLo));
          ctx.lineTo(px + 4, y(pt.errLo));
          ctx.moveTo(px - 4, y(pt.errHi));
          ctx.lineTo(px + 4, y(pt.errHi));
          ctx.stroke();
        }
        ctx.globalAlpha = pt.alpha ?? 0.85;
        ctx.fillStyle = pt.color;
        ctx.beginPath();
        ctx.arc(px, py, pt.radius ?? 4, 0, Math.PI * 2);
        ctx.fill();
        if (pt.stroke) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = pt.stroke;
          ctx.lineWidth = pt.lineWidth ?? 2;
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
      for (const marker of markers) {
        ctx.strokeStyle = ctx.fillStyle = marker.color;
        ctx.lineWidth = 1.5;
        ctx.setLineDash(marker.dash || []);
        ctx.beginPath();
        ctx.moveTo(x(marker.x), top);
        ctx.lineTo(x(marker.x), bottom);
        ctx.stroke();
        for (const dot of marker.dots || []) {
          ctx.fillStyle = dot.color;
          ctx.beginPath();
          ctx.arc(x(marker.x), y(dot.y), 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
    new ResizeObserver(draw).observe(canvas);
    const update = next => { model = next; draw(); };
    update.pick = (clientX, clientY, items) => {
      if (!layout || !items.length) return null;
      const box = canvas.getBoundingClientRect();
      const px = clientX - box.left, py = clientY - box.top;
      const toX = value => layout.left + (value - layout.xRange[0]) / layout.xSpan * (layout.right - layout.left);
      const toY = value => layout.bottom - (value - layout.yRange[0]) / layout.ySpan * (layout.bottom - layout.top);
      let best = null, bestDist = 28 * 28;
      for (const item of items) {
        const dx = toX(item.x) - px, dy = toY(item.y) - py;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestDist) { bestDist = d2; best = item; }
      }
      return best;
    };
    return update;
  }

  function modelRows(id, scores, active, unit) {
    rows(id, scores.map(({model, mae, max}) => [model, unit(mae), unit(max)]));
    Array.from(get(id).rows).forEach((row, index) => {
      row.classList.toggle("dl-selected", scores[index].model === active);
    });
  }

  function range(series, include = []) {
    const values = [...series.flatMap(line => line.points.map(point => point[1])), ...include];
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = Math.max(0.035 * (max - min), 0.07);
    return [min - pad, max + pad];
  }

  function play(button, panel, next, period) {
    let timer;
    function stop() {
      clearInterval(timer);
      timer = undefined;
      get(button).textContent = "Play";
    }
    get(panel).addEventListener("study-hide", stop);
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    get(button).addEventListener("click", () => {
      if (timer) return stop();
      let first = true;
      timer = setInterval(() => {
        if (!next(first)) stop();
        first = false;
      }, period);
      get(button).textContent = "Pause";
    });
    return stop;
  }

  function scores(group) {
    const named = new Map();
    for (const row of group) {
      const error = Math.abs(row.predicted - row.observed);
      if (!named.has(row.model)) named.set(row.model, []);
      named.get(row.model).push(error);
    }
    return [...named].map(([model, errors]) => ({
      model, mae: errors.reduce((sum, value) => sum + value, 0) / errors.length,
      max: Math.max(...errors)
    })).sort((a, b) => a.mae - b.mae);
  }

  function rulView(rul, early22, cells) {
    const show = chart("rul-chart");
    const showPeer = chart("rul-peer-chart");
    const split = get("rul-split"), splitWrap = get("rul-split-wrap");
    const protocol = get("rul-protocol"), anchor = get("rul-cycle");
    const selectedBattery = get("rul-battery"), selectedModel = get("rul-model");
    if (!early22) {
      split.value = "fixed4";
      splitWrap.hidden = true;
    }

    function activeRecords(protocolVal, cycleVal) {
      if (split.value === "loco22" && early22) {
        return early22.records
          .filter(row => row.cycle === cycleVal && row.protocol === protocolVal)
          .flatMap(row => Object.entries(row.models).map(([modelName, predictedVal]) => ({
            cell: row.cell, cycle: row.cycle, protocol: row.protocol, model: modelName,
            observed: row.observed, predicted: predictedVal, eol: row.eol,
            lower90: modelName === "Hybrid PI-Transformer" ? row.lower90 : null,
            upper90: modelName === "Hybrid PI-Transformer" ? row.upper90 : null,
            chargeEol: null, differentialEol: null,
          })));
      }
      return rul.records.filter(row => row.cycle === cycleVal && row.protocol === protocolVal);
    }

    function syncBatteries() {
      const pool = split.value === "loco22" && early22 ? early22.cells : rul.cells;
      const keep = pool.includes(selectedBattery.value) ? selectedBattery.value : rul.peer.cells[0];
      select("rul-battery", pool, keep, names);
    }

    function updateModels() {
      if (split.value === "loco22" && early22) {
        const keep = early22.models.includes(selectedModel.value) ? selectedModel.value : early22.models[0];
        select("rul-model", early22.models, keep);
        return;
      }
      const models = [...new Set(rul.records.filter(row => row.protocol === protocol.value).map(row => row.model))];
      const fallback = [latest, attention, "Hybrid PI-Transformer", ensemble, "Notebook 11"].find(m => models.includes(m));
      const preferred = models.includes(selectedModel.value) ? selectedModel.value : fallback;
      select("rul-model", models.sort((a, b) => a === fallback ? -1 : b === fallback ? 1 : a.localeCompare(b)), preferred);
    }

    function render() {
      const cycle = Number(anchor.value);
      const isLoco = split.value === "loco22" && Boolean(early22);
      set("rul-cohort", isLoco
        ? `${early22.cells.length} verified batteries across five folds. Each test battery was excluded from training.`
        : `Fixed test set of ${rul.cells.length} batteries at cycles 50 and 100.`);
      const group = activeRecords(protocol.value, cycle);
      const picked = group.filter(row => row.model === selectedModel.value);
      const row = picked.find(item => item.cell === selectedBattery.value) || picked[0];
      const cohort = picked.map(item => ({...item, error: Math.abs(item.predicted - item.observed)}))
        .sort((a, b) => b.error - a.error);
      const total = cohort.reduce((sum, item) => sum + item.error, 0);
      const worst = cohort[0];
      const trace = cells[row.cell];
      const full = trace.cycles.map((c, index) => [c, trace.measured[index]]);
      const prefix = full.filter(point => point[0] < cycle);
      const outcome = get("rul-outcome").checked;
      const series = [{points: prefix, color: measured}];
      if (outcome) series.push({points: full.filter(point => point[0] >= cycle - 1), color: later, dash: [5, 4]});
      const forecastEol = cycle + row.predicted;
      const hasCi = Number.isFinite(row.lower90) && Number.isFinite(row.upper90);
      const verticalBands = hasCi ? [{x0: cycle + row.lower90, x1: cycle + row.upper90, color: predicted, alpha: 0.16}] : [];
      const markers = [{x: cycle, color: muted, dash: [3, 4]}, {x: forecastEol, color: predicted, dash: [5, 3]}];
      if (outcome) markers.push({x: row.eol, color: recorded});
      const bandRight = hasCi ? cycle + row.upper90 : forecastEol;
      const xMax = Math.ceil(Math.max(forecastEol, bandRight, outcome ? full.at(-1)[0] : cycle) / 10) * 10;
      show({series, xRange: [0, xMax], yRange: range(series, [80]), horizontal: [80], markers, verticalBands});

      const difference = row.predicted - row.observed;
      set("rul-measured", cycles(row.observed));
      set("rul-predicted", cycles(row.predicted));
      get("rul-ci").hidden = !hasCi;
      get("rul-ci-key").hidden = !hasCi;
      if (hasCi) {
        set("rul-ci", `90% CI: ${format(row.lower90, 1)}–${format(row.upper90, 1)} cycles (EOL ${format(cycle + row.lower90, 0)}–${format(cycle + row.upper90, 0)})`);
      }
      set("rul-error", cycles(Math.abs(difference)));
      set("rul-direction", Math.abs(difference) < 0.005 ? "Forecast matched the measured end of life." :
        difference < 0 ? "Forecast was too early." : "Forecast was too late.");
      const currentCharge = protocol.value === "current_charge" ? " The current charge was also available." : "";
      set("rul-context", `At cycle ${cycle}, ${cycle - 1} discharges had been observed.${currentCharge} ` +
        `Predicted EOL was cycle ${format(forecastEol, 1)}. Measured EOL was cycle ${row.eol}.`);
      set("rul-mae", cycles(total / cohort.length));
      set("rul-max", cycles(worst.error));
      get("rul-contributors").replaceChildren(...cohort.map(item => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "dl-bar";
        button.setAttribute("aria-pressed", String(item.cell === row.cell));
        const text = document.createElement("span");
        text.className = "dl-bar-top";
        [names(item.cell), cycles(item.error)].forEach(value => {
          const label = document.createElement("span");
          label.textContent = value;
          text.append(label);
        });
        const meter = document.createElement("span");
        meter.className = "dl-meter";
        meter.setAttribute("aria-hidden", "true");
        const fill = document.createElement("span");
        fill.style.width = (worst.error ? item.error / worst.error * 100 : 0) + "%";
        meter.append(fill);
        button.append(text, meter);
        button.addEventListener("click", () => { stop(); selectedBattery.value = item.cell; render(); });
        return button;
      }));
      const others = (total - worst.error) / Math.max(1, cohort.length - 1);
      set("rul-impact", total ? `${names(worst.cell)} accounts for ${format(worst.error / total * 100, 0)}% of total absolute error. ` +
        `The other ${cohort.length - 1} averaged ${cycles(others)}.` : `All ${cohort.length} forecasts matched the recorded outcomes.`);
      modelRows("rul-model-comparison", scores(group), row.model, cycles);

      const comparison = rul.peer.checkpoints[cycle];
      const until = comparison.cycles.at(-1);
      const [short, long] = [...rul.peer.eol].sort((a, b) => a - b);
      set("rul-peer-note", `Through cycle ${until}, their SOH curves differed by ${pp(comparison.rms)} RMS. ` +
        `They reached EOL at cycles ${short} and ${long}, a ${long - short}-cycle gap.`);
      const peerLines = [
        {points: comparison.cycles.map((value, i) => [value, comparison.left[i]]), color: measured},
        {points: comparison.cycles.map((value, i) => [value, comparison.right[i]]), color: predicted, dash: [4, 3]},
      ];
      showPeer({series: peerLines, xRange: [1, until], yRange: range(peerLines), precision: 1});
      const branch = get("rul-branches");
      branch.hidden = row.model !== latest && row.model !== attention && row.chargeEol === null;
      if (row.model === latest) {
        branch.textContent = "Early extension · The 3C memory correction uses this split’s training batteries. 2C retains Notebook 29.";
      } else if (row.model === attention) {
        branch.textContent = "Notebook 29 uses ridge regression for 2C batteries and a hybrid attention model for 3C batteries.";
      } else if (!branch.hidden) {
        const kept = cycle === 100 && rul.weights[cycle]?.[2] === 1
          ? " Development validation retained the cycle-50 EOL estimate at this checkpoint."
          : "";
        branch.textContent = `For ${names(row.cell)}, the charge branch estimated EOL at cycle ${format(row.chargeEol, 1)} ` +
          `and the differential discharge branch at cycle ${format(row.differentialEol, 1)}.${kept}`;
      }
      const covNote = get("rul-coverage-note");
      covNote.hidden = !isLoco;
      if (isLoco) {
        const score = early22.metrics.find(m => m.protocol === protocol.value && m.cycle === cycle &&
          m.cohort === "All" && m.model === row.model);
        const coverage = Number.isFinite(score.cov90) ? " · 90% interval coverage " + percentage(score.cov90) : "";
        covNote.textContent = row.model + " · EOL MAPE " + percentage(score.mape) + coverage;
      }
    }
    syncBatteries();
    updateModels();
    const stop = play("rul-play", "dl-rul-panel", first => {
      if (first && anchor.value === "100") {
        anchor.value = "50";
        render();
        return true;
      }
      anchor.value = "100";
      render();
      return false;
    }, 1050);
    split.addEventListener("change", () => {
      stop();
      syncBatteries();
      updateModels();
      render();
    });
    [selectedBattery, selectedModel, anchor, get("rul-outcome")].forEach(control => control.addEventListener("change", () => {
      stop();
      render();
    }));
    protocol.addEventListener("change", () => {
      stop();
      updateModels();
      render();
    });
    get("rul-inspect-peer").addEventListener("click", () => {
      stop();
      selectedBattery.value = rul.peer.cells[0];
      protocol.value = "completed_history";
      updateModels();
      render();
      get("rul-life-title").scrollIntoView({block: "nearest"});
    });
    get("dl-rul-panel").addEventListener("study-show", render);
  }

  function rollingView(rolling) {
    const show = chart("rol-chart");
    const battery = get("rol-battery"), model = get("rol-model"), compare = get("rol-compare");
    const stage = get("rol-stage"), cohort = get("rol-cohort-filter"), slider = get("rol-slider");
    const intervalModel = "Hybrid PI-Transformer";
    const cens = rolling.cells[rolling.censoredCell];
    const current = () => rolling.cells[battery.value];
    const scores = () => rolling.metrics.find(m => m.stage === stage.value && m.cohort === cohort.value);
    const labels = cell => cell === rolling.censoredCell ? names(cell) + " (censored)" : names(cell);
    select("rol-battery", Object.keys(rolling.cells), Object.keys(rolling.cells)[0], labels);
    select("rol-stage", rolling.stages, rolling.stages[0]);

    function syncModels(previous) {
      const choices = Object.keys(current().models);
      select("rol-model", choices, model.value);
      const refs = choices.filter(name => name !== model.value);
      select("rol-compare", refs, refs.includes(compare.value) ? compare.value : previous);
      slider.max = String(current().cycles.length - 1);
    }

    function benchmark() {
      const group = scores(), name = model.value, peak = group.worst[name];
      set("rol-stage-cohort", group.cells + " batteries · " + group.rows + " checkpoints · Lower is better");
      set("rol-stage-mae", cycles(group.models[name]));
      set("rol-stage-max", cycles(peak.error));
      const ranked = Object.keys(group.models).sort((a, b) => group.models[a] - group.models[b]);
      rows("rol-model-comparison", ranked.map(key => [key, format(group.models[key]), format(group.worst[key].error)]));
      get("rol-model-comparison").rows[ranked.indexOf(name)].classList.add("dl-selected");
      const note = name === intervalModel ? " Interval coverage " + percentage(group.cov90) + "." : "";
      set("rol-stage-note", "Errors in cycles. Each battery counts equally in the average. " +
        "The maximum is the largest single miss." + note +
        (name === latest ? " Notebook 36 refines 3C forecasts. The censored example uses Notebook 29." : "") +
        (name === attention ? " Notebook 29 uses attention for 3C. For 2C, ridge regression estimates end of life using up to 149 completed cycles. Later forecasts count down from that estimate." : ""));
      set("rol-worst", "Inspect largest error · " + names(peak.cell) + " · cycle " + peak.cycle);

      // This battery has a known survival floor, but no target for error scoring.
      const censName = cens.models[name] ? name : cens.models[attention] ? attention : Object.keys(cens.models)[0];
      const ends = cens.models[censName].map((p, i) => p + cens.cycles[i]);
      set("rol-censored-summary", names(rolling.censoredCell) + " reached cycle " + cens.lastObs +
        " at " + percentage(cens.lastSoh) + " SOH. Its actual end of life is unknown, so it is excluded from scores. " +
        censName + " projected end of life between cycles " + format(Math.min(...ends), 1) +
        " and " + format(Math.max(...ends), 1) + " across " + ends.length + " forecasts.");
    }

    function render() {
      const trace = current(), idx = Number(slider.value), cycle = trace.cycles[idx];
      const isCens = trace.status === "right_censored";
      const truth = isCens ? trace.minSurvivingRul : trace.observed;
      const forecast = trace.models[model.value], reference = trace.models[compare.value];
      const pred = forecast[idx], other = reference[idx];
      const errorView = !isCens && get("rol-error-view").checked;
      const hasBand = !errorView && model.value === intervalModel;
      get("rol-error-toggle").hidden = isCens;
      get("rol-key-limit").hidden = !errorView;
      get("rol-key-truth").hidden = errorView;
      set("rol-life-title", errorView ? "Absolute error · lower is better" : "Remaining life over time");
      get("rol-chart").setAttribute("aria-label", errorView
        ? "Absolute errors of the two models at each checkpoint, with a 20-cycle target"
        : "Measured and predicted remaining life at each issue cycle");
      set("rol-position", "Cycle " + cycle + " (" + (idx + 1) + "/" + trace.cycles.length + ")");
      slider.setAttribute("aria-valuetext", "Cycle " + cycle);
      set("rol-badge", names(battery.value) + " · Fold " + trace.fold +
        (isCens ? " · Censored at " + trace.lastObs : " · Observed EOL " + trace.eol));
      set("rol-key-model", model.value);
      set("rol-key-reference", compare.value);
      get("rol-key-band").hidden = !hasBand;
      set("rol-predicted", cycles(pred));
      set("rol-ci", hasBand ? "90% prediction interval " + format(trace.lower90[idx], 1) + "–" +
        format(trace.upper90[idx], 1) + " cycles" : "Projected end of life at cycle " + format(cycle + pred, 1));
      set("rol-measured", isCens ? format(truth[idx], 0) + "+ cycles" : cycles(truth[idx]));
      set("rol-measured-label", isCens ? "Minimum remaining life" : "Measured remaining life");
      set("rol-key-truth", isCens ? "Minimum survival" : "Measured RUL");
      set("rol-soh-now", "SOH " + percentage(trace.soh[idx]) + (isCens ? " · No observed failure" :
        " · " + format(trace.lifeFrac[idx], 1) + "% of life elapsed"));
      const diff = pred - truth[idx];
      set("rol-error-label", isCens ? "Margin above survival floor" : "Absolute error · lower is better");
      set("rol-error", cycles(isCens ? diff : Math.abs(diff)));
      set("rol-direction", isCens ? "Actual error unknown" : Math.abs(diff) < .005 ? "Matches measured life" :
        (diff < 0 ? "Underestimates" : "Overestimates") + " remaining life");
      let context = compare.value + " predicted " + cycles(other) + ".";
      if (!isCens) {
        const gain = Math.abs(other - truth[idx]) - Math.abs(diff);
        context += Math.abs(gain) < .005 ? " Both forecasts have the same error." :
          " The selected model's error is " + cycles(Math.abs(gain)) + (gain > 0 ? " lower." : " higher.");
        const errors = forecast.map((p, i) => Math.abs(p - truth[i]));
        set("rol-battery-stats", "This battery · " + errors.length + " checkpoints · Average error " +
          cycles(errors.reduce((a,b) => a + b, 0) / errors.length) + " · Largest error " + cycles(Math.max(...errors)));
      }
      get("rol-battery-stats").hidden = isCens;
      set("rol-context", context);

      const series = [], dots = [], bands = [];
      function line(values, color, dash = []) {
        const points = trace.cycles.map((c, i) => [c, values[i]]);
        series.push({points: points.slice(idx), color, dash, alpha: .3, thin: true},
                    {points: points.slice(0, idx + 1), color, dash});
        dots.push({y: values[idx], color});
      }
      const plotted = values => errorView ? values.map((v, i) => Math.abs(v - truth[i])) : values;
      const refLine = plotted(reference), modelLine = plotted(forecast);
      line(refLine, recorded, [4, 3]);
      if (!errorView) line(truth, measured, isCens ? [5, 4] : []);
      line(modelLine, predicted);
      if (hasBand) {
        const points = trace.cycles.map((c, i) => [c, trace.lower90[i], trace.upper90[i]]);
        bands.push({points: points.slice(idx), alpha: .07}, {points: points.slice(0, idx + 1), alpha: .18});
      }
      const max = errorView ? Math.max(20, ...refLine, ...modelLine)
        : Math.max(10, ...truth, ...forecast, ...reference, ...(hasBand ? trace.upper90 : []));
      show({series, bands, xRange: [trace.cycles[0], trace.cycles.at(-1)], yRange: [0, Math.ceil(max * 1.05)],
            markers: [{x: cycle, color: muted, dots}], horizontal: errorView ? [20] : [],
            xLabel: "Issue cycle", yLabel: errorView ? "Absolute error (cycles)" : "Remaining life (cycles)"});
    }

    const stop = play("rol-play", "dl-rolling-panel", first => {
      const idx = Number(slider.value), end = Number(slider.max);
      slider.value = String(first && idx === end ? 0 : Math.min(end, idx + 1));
      render();
      return Number(slider.value) < end;
    }, 450);
    function jump(cell, cycle) {
      stop();
      battery.value = cell;
      syncModels();
      slider.value = String(Math.max(0, current().cycles.indexOf(cycle)));
      benchmark();
      render();
    }
    let previous = rolling.models[0];
    battery.addEventListener("change", () => jump(battery.value, 50));
    model.addEventListener("change", () => {
      stop();
      syncModels(previous);
      previous = model.value;
      benchmark();
      render();
    });
    compare.addEventListener("change", () => { stop(); render(); });
    get("rol-error-view").addEventListener("change", render);
    [stage, cohort].forEach(c => c.addEventListener("change", benchmark));
    slider.addEventListener("input", () => { stop(); render(); });
    get("rol-worst").addEventListener("click", () => {
      const peak = scores().worst[model.value];
      jump(peak.cell, peak.cycle);
      get("rol-life-title").scrollIntoView({block: "nearest"});
    });
    get("rol-inspect-censored").addEventListener("click", () => {
      jump(rolling.censoredCell, cens.cycles.at(-1));
      get("rol-life-title").scrollIntoView({block: "nearest"});
    });
    jump(battery.value, 50);
    get("dl-rolling-panel").addEventListener("study-show", render);
  }

  function multiprotocolView(mp) {
    const show = chart("mp-chart");
    const batchSel = get("mp-batch"), cycleSel = get("mp-cycle");
    const modelSel = get("mp-model"), recSel = get("mp-record");
    const recKey = r => `${r.cell}@${r.cycle}`;
    let activeFiltered = [];

    select("mp-batch", mp.batches, "All", b => b === "All" ? "All 5 protocols (46 cells)" : b);
    select("mp-model", mp.models, mp.models[0]);

    function getFiltered() {
      return mp.records.filter(r =>
        (batchSel.value === "All" || r.batch === batchSel.value) &&
        (cycleSel.value === "all" || r.cycle === Number(cycleSel.value))
      );
    }

    function syncRecords() {
      const prev = recSel.value;
      activeFiltered = getFiltered();
      const keys = activeFiltered.map(recKey);
      const mapLabel = key => {
        const rec = activeFiltered.find(r => recKey(r) === key);
        return `${names(rec.cell)} · cycle ${rec.cycle} (EOL ${rec.eol})`;
      };
      select("mp-record", keys, keys.includes(prev) ? prev : keys[0], mapLabel);
    }

    function render() {
      if (!activeFiltered.length) syncRecords();
      const modelName = modelSel.value;
      const picked = activeFiltered.find(r => recKey(r) === recSel.value) || activeFiltered[0];
      const errors = activeFiltered.map(r => Math.abs(r.models[modelName] - r.observed));
      const medErrors = activeFiltered.map(r => Math.abs(r.models["Protocol Median"] - r.observed));
      const mapes = activeFiltered.map(r => Math.abs(r.models[modelName] - r.observed) / r.eol * 100);
      const avgMae = errors.reduce((s, v) => s + v, 0) / errors.length;
      const medMae = medErrors.reduce((s, v) => s + v, 0) / medErrors.length;
      const avgMape = mapes.reduce((s, v) => s + v, 0) / mapes.length;
      const within10 = errors.filter((e, i) => e / activeFiltered[i].eol <= 0.10).length / errors.length * 100;
      const cov90 = activeFiltered.filter(r => r.observed >= r.lower90 && r.observed <= r.upper90).length / errors.length * 100;

      set("mp-mae", cycles(avgMae));
      const delta = medMae - avgMae;
      set("mp-vs-median", "Protocol Median · " + cycles(medMae) + " · Selected error is " +
        cycles(Math.abs(delta)) + (delta >= 0 ? " lower." : " higher."));
      set("mp-mape", percentage(avgMape));
      set("mp-coverage", modelName === "Hybrid PI-Transformer"
        ? `Within 10% EOL: ${format(within10, 1)}% · 90% CI cov: ${format(cov90, 1)}% (${activeFiltered.length} pts).`
        : `Within 10% EOL: ${format(within10, 1)}% across ${activeFiltered.length} checkpoints.`);

      const recErr = Math.abs(picked.models[modelName] - picked.observed);
      const predEol = picked.cycle + picked.models[modelName];
      set("mp-inspected-err", cycles(recErr));
      set("mp-inspected-detail", `${names(picked.cell)} at cycle ${picked.cycle}: predicted EOL ${format(predEol, 1)} vs observed ${picked.eol}.`);
      set("mp-range-note", `Observed lifetimes ${mp.eolRange[0]}–${mp.eolRange[1]} cycles · Fold ${picked.fold} (${picked.batch})`);

      const showCi = modelName === "Hybrid PI-Transformer";
      get("mp-ci-key").hidden = !showCi;
      const scatter = activeFiltered.map(r => {
        const isSel = recKey(r) === recKey(picked);
        const yVal = r.cycle + r.models[modelName];
        return {
          x: r.eol, y: yVal, r,
          color: batchColors[r.batch] || measured,
          radius: isSel ? 6.5 : 3.8,
          alpha: isSel ? 1 : 0.78,
          stroke: isSel ? "#ffffff" : null,
          lineWidth: isSel ? 2 : 0,
          errLo: isSel && showCi ? r.cycle + r.lower90 : null,
          errHi: isSel && showCi ? r.cycle + r.upper90 : null,
        };
      });
      const yVals = scatter.flatMap(pt => [pt.y, pt.x, pt.errLo, pt.errHi].filter(Number.isFinite));
      const loBound = Math.floor(Math.min(...yVals) / 50) * 50;
      const hiBound = Math.ceil(Math.max(...yVals) / 50) * 50;
      show({
        scatter, diagonal: true,
        xRange: [Math.min(100, loBound), Math.max(820, hiBound)],
        yRange: [Math.min(100, loBound), Math.max(820, hiBound)],
        xLabel: "Measured EOL (cycle)", yLabel: "Predicted EOL (cycle)",
      });
      set("mp-context", `${names(picked.cell)} (Fold ${picked.fold}, batch ${picked.batch}, cycle ${picked.cycle}): predicted RUL ${format(picked.models[modelName], 1)} vs observed ${format(picked.observed, 1)} cycles` +
        (showCi ? ` (90% CI ${format(picked.lower90, 1)}–${format(picked.upper90, 1)}).` : ".") +
        (modelName === latest ? " Multi-protocol extension · Only 3C uses the memory correction. Other protocols retain Notebook 29." : "") +
        (modelName === attention && ["RW", "R2.5"].includes(picked.batch)
          ? " Notebook 29 keeps the early end-of-life estimate fixed for this protocol." : "") +
        " Click any point to inspect.");

      const protOrder = ["2C", "3C", "R2.5", "R3", "RW", "All"];
      const checkpoints = mp.records.filter(r => cycleSel.value === "all" || r.cycle === Number(cycleSel.value));
      set("mp-cohort", new Set(checkpoints.map(r => r.cell)).size + " verified batteries · " +
        checkpoints.length + " forecasts · " + (cycleSel.value === "all" ? "All checkpoints" : "Cycle " + cycleSel.value));
      rows("mp-protocol-table", protOrder.map(p => {
        const group = checkpoints.filter(r => p === "All" || r.batch === p);
        const errors = group.map(r => Math.abs(r.models[modelName] - r.observed));
        const avg = values => values.reduce((sum, x) => sum + x, 0) / values.length;
        const mape = avg(errors.map((x,i) => x / group[i].eol)) * 100;
        const medianBaseline = avg(group.map(r => Math.abs(r.models["Protocol Median"] - r.observed)));
        return [p, String(new Set(group.map(r => r.cell)).size), format(avg(errors)),
          format(Math.max(...errors), 1), format(medianBaseline), percentage(mape)];
      }));
      Array.from(get("mp-protocol-table").rows).forEach((r, i) => {
        r.classList.toggle("dl-selected", protOrder[i] === batchSel.value);
      });

      const ranked = activeFiltered.map(r => ({...r, err: Math.abs(r.models[modelName] - r.observed)}))
        .sort((a, b) => b.err - a.err);
      const topErr = ranked[0]?.err || 1;
      get("mp-contributors").replaceChildren(...ranked.map(item => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "dl-bar";
        button.setAttribute("aria-pressed", String(recKey(item) === recKey(picked)));
        const text = document.createElement("span");
        text.className = "dl-bar-top";
        [`${names(item.cell)} @c${item.cycle}`, cycles(item.err)].forEach(val => {
          const span = document.createElement("span");
          span.textContent = val;
          text.append(span);
        });
        const meter = document.createElement("span");
        meter.className = "dl-meter";
        meter.setAttribute("aria-hidden", "true");
        const fill = document.createElement("span");
        fill.style.width = (item.err / topErr * 100) + "%";
        meter.append(fill);
        button.append(text, meter);
        button.addEventListener("click", () => { recSel.value = recKey(item); render(); });
        return button;
      }));
    }

    syncRecords();
    [batchSel, cycleSel].forEach(c => c.addEventListener("change", () => { syncRecords(); render(); }));
    [modelSel, recSel].forEach(c => c.addEventListener("change", render));
    get("mp-chart").addEventListener("click", event => {
      const modelName = modelSel.value;
      const pts = activeFiltered.map(r => ({x: r.eol, y: r.cycle + r.models[modelName], key: recKey(r)}));
      const hit = show.pick(event.clientX, event.clientY, pts);
      if (hit) { recSel.value = hit.key; render(); }
    });
    render();
    get("dl-mp-panel").addEventListener("study-show", render);
  }

  function sohView(soh) {
    const show = chart("soh-chart");
    const selectedBattery = get("soh-battery"), selectedModel = get("soh-model");
    const windowChoice = get("soh-window"), slider = get("soh-slider");
    const errorView = get("soh-error-view");
    const pp3 = value => format(value, 3) + " pp";
    const preferred = soh.models.online_soh_pct ? "online_soh_pct" : v4;
    const timing = {
      online_soh_pct: "Notebook 30 · Starts with charging data and prior discharges. A voltage jump under load triggers a later update using the capacity delivered so far.",
      history_soh_pct: "Notebook 30 · Before discharge. Uses this charge and available past discharges. The estimate stays fixed during this discharge.",
      charge30_soh_pct: "Notebook 30 · Uses charging data and the subsequent rest, before discharge.",
      charge_alarm_soh_pct: "Notebook 30 · Starts with the completed charge and rest, without prior discharges. A voltage jump under load triggers a later update to the capacity already delivered.",
      partial_soh_pct: "Notebook 30 · Late in discharge. Uses the discharge trace through 2.80 V or an earlier voltage alarm."
    };
    const audited = Object.entries(soh.cells).flatMap(([cell, trace]) =>
      Object.entries(trace.flags).map(([cycle, flag]) => ({cell, cycle: Number(cycle), flag})));
    function windowIndices(trace) {
      return trace.cycles.flatMap((cycle, i) => {
        if (windowChoice.value === "first" && cycle > 10) return [];
        if (windowChoice.value === "last" && !trace.last.includes(cycle)) return [];
        return [i];
      });
    }
    function curve() {
      const trace = soh.cells[selectedBattery.value];
      const window = windowIndices(trace);
      return {trace, window, index: window[Number(slider.value)]};
    }
    function render() {
      const {trace, window, index} = curve();
      const cycle = trace.cycles[index], prediction = trace.predictions[selectedModel.value];
      const metric = soh.metrics[selectedModel.value][windowChoice.value];
      const alarm = trace.alarms?.[cycle];
      set("soh-timing", timing[selectedModel.value] || "Notebook 24 · Estimated from the charging trace before the current discharge.");
      set("soh-position", `Cycle ${cycle}`);
      slider.setAttribute("aria-valuetext", `Cycle ${cycle}`);
      const fold = trace.fold.replace(/^fold_/, "");
      set("soh-rate", `${names(selectedBattery.value)} · Test fold ${fold}`);
      set("soh-measured", percentage(trace.measured[index]));
      set("soh-predicted", percentage(prediction[index]));
      set("soh-error", pp3(Math.abs(trace.measured[index] - prediction[index])));
      set("soh-cohort", `${metric.cells} batteries across ${soh.foldCount} test folds · ${metric.rows.toLocaleString("en")} scored cycles`);
      set("soh-mae", format(metric.mae, 4) + " pp");
      set("soh-max", pp3(metric.max));
      const met = metric.mae < 0.05 && metric.max < 1;
      get("soh-targets").classList.toggle("met", met);
      set("soh-targets", (met ? "Both targets met" : "Targets not both met") +
        " · MAE under 0.050 pp and maximum under 1.000 pp");
      const quality = trace.flags[cycle]
        ? "The discharge audit flagged the measurement at this cycle."
        : trace.chargeFlags.includes(cycle) ? "This charge was unusually different from the preceding charges."
        : trace.phaseConflicts.includes(cycle) ? "The constant-current and constant-voltage charge signals disagreed."
        : "The measured value comes from the recorded discharge capacity.";
      set("soh-quality", quality);
      get("soh-alarm").hidden = !alarm;
      if (alarm) {
        set("soh-alarm", `A voltage jump occurred ${format(alarm.seconds)} s into discharge. ` +
          `Notebook 30 online changed from ${percentage(trace.predictions.history_soh_pct[index])} before load ` +
          `to ${percentage(trace.predictions.online_soh_pct[index])} at the alarm. ` +
          `The delivered capacity at that point was at least ${percentage(alarm.delivered)} of nominal capacity. The recorded label is included in the scores.`);
      }
      const errors = errorView.checked;
      const lines = errors
        ? [[prediction.map((value, i) => Math.abs(value - trace.measured[i])), predicted]]
        : [[trace.measured, measured], [prediction, predicted]];
      set("soh-life-title", errors ? "Absolute SOH error" : "SOH across cycles");
      get("soh-key-measured").hidden = errors;
      set("soh-key-model", errors ? "Absolute error" : "Estimated");
      set("soh-key-threshold", errors ? "1 pp target" : "80% EOL threshold");
      get("soh-chart").setAttribute("aria-label", errors ? "Absolute SOH error in percentage points over the selected cycles" :
        "Measured and estimated SOH over the selected cycles");
      const series = [];
      const position = Number(slider.value);
      lines.forEach(([values, color]) => {
        const points = window.map(i => [trace.cycles[i], values[i]]);
        series.push({points: points.slice(position), color, alpha: 0.30, thin: true});
        series.push({points: points.slice(0, position + 1), color});
      });
      const limits = range(series, errors ? [0, 1] : [80]);
      show({series, xRange: [trace.cycles[window[0]], trace.cycles[window.at(-1)]],
        yRange: errors ? [0, limits[1]] : limits, horizontal: errors ? [1] : [80],
        yLabel: errors ? "Error (pp)" : "SOH (%)", precision: errors ? 2 : 1,
        markers: [{x: cycle, color: muted, dots: lines.map(([values, color]) => ({y: values[index], color}))}]});
      modelRows("soh-model-comparison", Object.entries(soh.models).map(([key, model]) =>
        ({model, ...soh.metrics[key][windowChoice.value]})), soh.models[selectedModel.value], pp3);
    }
    function jump(targetCycle) {
      const trace = soh.cells[selectedBattery.value];
      const indices = windowIndices(trace);
      slider.max = String(indices.length - 1);
      const target = indices.findIndex(i => trace.cycles[i] === targetCycle);
      slider.value = String(target < 0 ? 0 : target);
      render();
    }

    select("soh-battery", Object.keys(soh.cells), audited[0]?.cell, names);
    select("soh-model", Object.keys(soh.models), preferred, key => soh.models[key]);
    const stop = play("soh-play", "dl-soh-panel", first => {
      const current = Number(slider.value), end = Number(slider.max);
      slider.value = String(first && current === end ? 0 : Math.min(end, current + 3));
      render();
      return Number(slider.value) < end;
    }, 100);
    [selectedBattery, windowChoice].forEach(control =>
      control.addEventListener("change", () => { stop(); jump(); }));
    selectedModel.addEventListener("change", () => { stop(); render(); });
    errorView.addEventListener("change", render);
    slider.addEventListener("input", () => { stop(); render(); });
    get("soh-inspect").addEventListener("click", () => {
      stop();
      const metric = soh.metrics[selectedModel.value][windowChoice.value];
      selectedBattery.value = metric.worstCell;
      jump(metric.worstCycle);
    });

    if (audited.length) {
      const {cell, cycle, flag} = audited[0];
      const trace = soh.cells[cell], index = trace.cycles.indexOf(cycle);
      const before = index > 0 ? ` from ${percentage(trace.measured[index - 1])}` : "";
      const voltage = Number.isFinite(flag.minimum) && Number.isFinite(flag.maximum)
        ? ` Active discharge readings ranged from ${format(flag.minimum)} to ${format(flag.maximum)} V. The discharge cutoff was 2.50 V.`
        : Number.isFinite(flag.minimum) ? ` The recorded minimum was ${format(flag.minimum)} V against the 2.50 V cutoff.` : "";
      set("soh-flag", `${names(cell)} at cycle ${cycle} was flagged. Measured SOH changed${before} to ${percentage(trace.measured[index])}.${voltage}`);
      const original = soh.metrics[v4].full, sensitivity = soh.evidence.sensitivity;
      set("soh-sensitivity", `All full-curve scores retain the flagged label. Without that row, V4's maximum changes from ${pp3(original.max)} to ${pp3(sensitivity.max)}. The online alarm was observed only once, so performance on new faults is uncertain.`);
      get("soh-flag-case").addEventListener("click", () => {
        stop();
        selectedBattery.value = cell;
        windowChoice.value = "full";
        jump(cycle);
      });
    } else {
      get("soh-flag-case").hidden = true;
      set("soh-flag", "This report contains no flagged discharge labels.");
    }
    if (soh.evidence.conflicts) {
      const conflict = soh.evidence.conflicts;
      set("soh-conflicts", `V4 averaged ${pp3(conflict.mae)} across the ${conflict.rows} cycles with conflicting charge phases, compared with ${pp3(soh.metrics[v4].full.mae)} across the full benchmark.`);
    }
    jump(audited[0]?.cycle);
    get("dl-soh-panel").addEventListener("study-show", render);
  }

  function finalView(data) {
    const ds = get("final-cohort"), cell = get("final-cell"), slider = get("final-slider");
    const show = chart("final-chart"), groups = Object.keys(data);
    const trace = () => data[ds.value][cell.value];
    const abs = (r, j = 2) => Math.abs(r[j] - r[1]);
    const avg = a => a.reduce((s,x) => s+x,0)/a.length;
    const traces = key => key === "All external"
      ? groups.filter(k => k !== "XJTU").flatMap(k => Object.values(data[k])) : Object.values(data[key]);
    rows("final-table", [...groups,"All external"].map(key => {
      const group = traces(key), points = group.flat();
      const mae = j => avg(group.map(g => avg(g.map(r => abs(r,j)))));
      const errors = points.map(r => abs(r)), peak = Math.max(...errors);
      const [a,b] = key === "XJTU" ? [4,15] : [7,25];
      return [key, group.length, points.length, format(mae(3),3), format(mae(2),3),
        format(avg(errors),3), format(peak,3), mae(2)<a && peak<b ? "Met" : "Missed"];
    }));
    select("final-cohort",groups,"XJTU");
    function render() {
      const g = trace(), i = +slider.value, [t,y,p,old] = g[i];
      const error = get("final-mode").selectedIndex === 1;
      set("final-title", names(cell.value)+" · Cycle "+t);
      set("final-position", (i+1)+" / "+g.length);
      set("final-truth",cycles(y));
      set("final-pred",cycles(p));
      set("final-error",cycles(abs(g[i])));
      set("final-old",ds.value==="XJTU" ? "Notebook 29" : "Notebook 32");
      set("final-note","Previous forecast "+cycles(old)+" · Previous error "+cycles(abs(g[i],3))+
        " · Projected end of life at cycle "+format(t+p,1));
      get("final-key").hidden = error;
      const series=[], dots=[];
      let high=1;
      for (const [j,color,dash] of [[3,recorded,[5,4]],[1,measured,[]],[2,predicted,[]]]) {
        if (error && j===1) continue;
        const points=g.map(r=>[r[0],error ? abs(r,j) : r[j]]);
        high=Math.max(high,...points.map(v=>v[1]));
        series.push({points:points.slice(i),color,dash,alpha:.25,thin:true},{points:points.slice(0,i+1),color,dash});
        dots.push({y:points[i][1],color});
      }
      show({series,bands:[],markers:[{x:t,color:muted,dots}],horizontal:[],
        xRange:[g[0][0],Math.max(g[0][0]+1,g.at(-1)[0])],yRange:[0,Math.ceil(high*1.08)],
        xLabel:"Issue cycle",yLabel:error?"Absolute error (cycles)":"RUL (cycles)"});
    }
    const stop=play("final-play","dl-final-panel",first=>{
      slider.value=first && slider.value===slider.max ? 0 : +slider.value+1;
      render();
      return slider.value!==slider.max;
    },500);
    function jump(i=0) {
      stop();
      slider.max=trace().length-1;
      slider.value=i;
      render();
    }
    function change() {
      const ids=Object.keys(data[ds.value]);
      select("final-cell",ids,ids[0],names);
      [...get("final-table").rows].forEach((row,i)=>row.classList.toggle("dl-selected",groups[i]===ds.value));
      jump();
    }
    get("final-worst").onclick=()=>{
      let peak=-1, index=0;
      for (const [id,g] of Object.entries(data[ds.value])) g.forEach((r,i)=>{
        if (abs(r)>peak) {peak=abs(r);cell.value=id;index=i;}
      });
      get("final-mode").selectedIndex=1;
      jump(index);
    };
    ds.onchange=change;
    cell.onchange=()=>jump();
    slider.oninput=()=>jump(+slider.value);
    get("final-mode").onchange=render;
    get("dl-final-panel").addEventListener("study-show",render);
    change();
  }

  function attentionView(cohorts) {
    const labels = Object.keys(cohorts);
    const cohort = get("attention-cohort"), cell = get("attention-cell");
    const slider = get("attention-slider"), mode = get("attention-mode");
    const show = chart("attention-chart");
    const trace = () => cohorts[cohort.value].traces[cell.value];
    rows("attention-table", labels.map(label => {
      const entry = cohorts[label];
      return [label, entry.split, Object.keys(entry.traces).length,
        ...entry.mae.map(value => format(value)), ...entry.worst.map(value => format(value))];
    }));
    select("attention-cohort", labels, labels[0]);

    function render() {
      const data = trace(), index = Number(slider.value);
      const [issue, truth, previous, current] = data[index];
      const error = mode.selectedIndex === 1;
      set("attention-title", names(cell.value) + " · Cycle " + issue);
      set("attention-position", (index + 1) + " / " + data.length);
      set("attention-method", cohorts[cohort.value].note);
      set("attention-detail", "Measured " + cycles(truth) +
        " · Previous forecast " + cycles(previous) + " (error " + format(Math.abs(previous - truth)) + ")" +
        " · Attention forecast " + cycles(current) + " (error " + format(Math.abs(current - truth)) + ")");
      get("attention-measured").hidden = error;
      const series = [], dots = [];
      let max = 1;
      for (const [column, color, dash] of [[1, measured, []], [2, recorded, [5, 4]], [3, predicted, []]]) {
        if (error && column === 1) continue;
        const points = data.map(row => [row[0], error ? Math.abs(row[column] - row[1]) : row[column]]);
        max = Math.max(max, ...points.map(point => point[1]));
        series.push({points: points.slice(index), color, dash, alpha: .25, thin: true},
          {points: points.slice(0, index + 1), color, dash});
        dots.push({y: points[index][1], color});
      }
      show({series, markers: [{x: issue, color: muted, dots}],
        xRange: [data[0][0], Math.max(data[0][0] + 1, data.at(-1)[0])],
        yRange: [0, Math.ceil(max * 1.08)], xLabel: "Issue cycle",
        yLabel: error ? "Absolute error (cycles)" : "RUL (cycles)"});
    }
    const stop = play("attention-play", "dl-attention-panel", first => {
      slider.value = first && slider.value === slider.max ? 0 : Number(slider.value) + 1;
      render();
      return slider.value !== slider.max;
    }, 500);
    function reset() {
      stop();
      slider.max = trace().length - 1;
      slider.value = 0;
      get("attention-play").disabled = trace().length < 2;
      render();
    }
    function changeCohort() {
      const cells = Object.keys(cohorts[cohort.value].traces);
      select("attention-cell", cells, cells[0], names);
      [...get("attention-table").rows].forEach((row, index) =>
        row.classList.toggle("dl-selected", labels[index] === cohort.value));
      reset();
    }
    cohort.onchange = changeCohort;
    cell.onchange = reset;
    mode.onchange = render;
    slider.oninput = () => { stop(); render(); };
    get("dl-attention-panel").addEventListener("study-show", render);
    changeCohort();
  }

  try {
    const payload = JSON.parse(get("dl-data").textContent);
    const prog = payload.prognostics;
    rulView(payload.rul, prog?.early22, payload.soh.cells);
    if (prog) {
      rollingView(prog.rolling);
      multiprotocolView(prog.multiprotocol);
    } else {
      get("dl-rolling-tab").hidden = true;
      get("dl-mp-tab").hidden = true;
    }
    sohView(payload.soh);
    get("dl-study").hidden = false;
    if (payload.final36) {
      get("dl-final-tab").hidden=false;
      finalView(payload.final36);
    }
    if (Object.keys(payload.attention42 || {}).length) {
      get("dl-attention-tab").hidden = false;
      attentionView(payload.attention42);
    }
    tabs("dl-tabs");
    if (location.hash === "#attention" && !get("dl-attention-tab").hidden) get("dl-attention-tab").click();
    if (location.hash === "#early") get("dl-rul-tab").click();
    if (location.hash === "#soh") get("dl-soh-tab").click();
    if (prog && location.hash === "#rolling") get("dl-rolling-tab").click();
    if (prog && location.hash === "#multi") get("dl-mp-tab").click();
  } catch (error) {
    get("dl-status").hidden = false;
    set("dl-status", "The saved benchmark could not be loaded. Rebuild the simulation data and reopen this page.");
    console.error(error);
  }
})();
