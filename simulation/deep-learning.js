"use strict";

(() => {
  const {get, select, rows, tabs, format} = study;
  const measured = "#73e0c8";
  const predicted = "#c6b7fa";
  const recorded = "#ffc598";
  const later = "#9aacc2";
  const muted = "#a9bbcd";
  const ensemble = "Charge + differential ensemble";
  const flagship = "hybrid_soh_pct";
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
        const keep = early22.models.includes(selectedModel.value) ? selectedModel.value : "Hybrid PI-Transformer";
        select("rul-model", early22.models, keep);
        return;
      }
      const models = [...new Set(rul.records.filter(row => row.protocol === protocol.value).map(row => row.model))];
      const fallback = models.includes("Hybrid PI-Transformer")
        ? "Hybrid PI-Transformer"
        : (protocol.value === "completed_history" ? ensemble : "Notebook 11");
      const preferred = models.includes(selectedModel.value) ? selectedModel.value : fallback;
      select("rul-model", models.sort((a, b) => a === fallback ? -1 : b === fallback ? 1 : a.localeCompare(b)), preferred);
    }

    function render() {
      const cycle = Number(anchor.value);
      const isLoco = split.value === "loco22" && Boolean(early22);
      set("rul-cohort", isLoco
        ? `5-fold LOCO held-out benchmark of ${early22.cells.length} verified batteries (2C + 3C) at cycles 50 and 100.`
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
      branch.hidden = row.chargeEol === null;
      if (!branch.hidden) {
        const kept = cycle === 100 && rul.weights[cycle]?.[2] === 1
          ? " Development validation retained the cycle-50 EOL estimate at this checkpoint."
          : "";
        branch.textContent = `For ${names(row.cell)}, the charge branch estimated EOL at cycle ${format(row.chargeEol, 1)} ` +
          `and the differential discharge branch at cycle ${format(row.differentialEol, 1)}.${kept}`;
      }
      const covNote = get("rul-coverage-note");
      covNote.hidden = !isLoco;
      if (isLoco) {
        const hybridM = early22.metrics.find(m => m.protocol === protocol.value && m.cycle === cycle && m.cohort === "All" && m.model === "Hybrid PI-Transformer");
        const medM = early22.metrics.find(m => m.protocol === protocol.value && m.cycle === cycle && m.cohort === "All" && m.model === "Protocol Median");
        if (hybridM && medM) {
          covNote.textContent = `Hybrid PI-Transformer achieved ${format(hybridM.cov90, 1)}% empirical 90% CI coverage and ${format(hybridM.mape, 2)}% MAPE across 22 held-out cells (vs ${format(medM.mape, 2)}% MAPE for Protocol Median).`;
        }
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
    const batSel = get("rol-battery"), modelSel = get("rol-model");
    const stageSel = get("rol-stage"), cohortSel = get("rol-cohort-filter");
    const slider = get("rol-slider");
    const labelCell = cell => cell === rolling.censoredCell ? `${names(cell)} (right-censored)` : names(cell);

    select("rol-battery", Object.keys(rolling.cells), Object.keys(rolling.cells)[0], labelCell);
    select("rol-stage", rolling.stages, rolling.stages[0]);

    function syncModels() {
      const trace = rolling.cells[batSel.value];
      const available = Object.keys(trace.models);
      const preferred = available.includes(modelSel.value) ? modelSel.value : "Hybrid PI-Transformer";
      select("rol-model", available, preferred);
    }

    function syncSlider(jumpEnd = false) {
      const trace = rolling.cells[batSel.value];
      slider.max = String(trace.cycles.length - 1);
      if (jumpEnd) slider.value = slider.max;
      else if (Number(slider.value) > Number(slider.max)) slider.value = "0";
    }

    function render() {
      const trace = rolling.cells[batSel.value];
      const idx = Math.min(Number(slider.value), trace.cycles.length - 1);
      const cycle = trace.cycles[idx];
      const isCens = trace.status === "right_censored";
      const predSeries = trace.models[modelSel.value];
      const pred = predSeries[idx];

      set("rol-position", `Cycle ${cycle} (${idx + 1}/${trace.cycles.length})`);
      slider.setAttribute("aria-valuetext", `Cycle ${cycle}`);
      set("rol-badge", `${names(batSel.value)} · Fold ${trace.fold} (${trace.batch}) · ${isCens ? "Right-censored at 395" : `Observed EOL ${trace.eol}`}`);
      set("rol-predicted", cycles(pred));
      set("rol-ci", `Hybrid 90% CI: ${format(trace.lower90[idx], 1)}–${format(trace.upper90[idx], 1)} cycles`);

      if (isCens) {
        set("rol-measured-label", "Verified survival floor");
        set("rol-measured", `${format(trace.minSurvivingRul[idx], 0)}+ cycles`);
        set("rol-soh-now", `SOH ${percentage(trace.soh[idx])} · Last measured cycle ${trace.lastObs} (${percentage(trace.lastSoh)}) with no crossing.`);
        set("rol-error-label", "Margin past last obs (395)");
        const predEol = cycle + pred;
        set("rol-error", `${predEol >= trace.lastObs ? "+" : ""}${format(predEol - trace.lastObs, 1)} cycles`);
        set("rol-direction", `Predicted EOL at cycle ${format(predEol, 1)} (status: right_censored).`);
        set("rol-key-truth", "Minimum survival (395 − cycle)");
        get("rol-key-nb11").hidden = true;
      } else {
        set("rol-measured-label", "Measured remaining life");
        set("rol-measured", cycles(trace.observed[idx]));
        set("rol-soh-now", `SOH ${percentage(trace.soh[idx])} · ${format(trace.lifeFrac[idx], 1)}% of ${trace.eol}-cycle life elapsed.`);
        set("rol-error-label", "Forecast error");
        const diff = pred - trace.observed[idx];
        set("rol-error", cycles(Math.abs(diff)));
        set("rol-direction", `Predicted EOL ${format(cycle + pred, 1)} vs observed ${trace.eol} (${Math.abs(diff) < 0.05 ? "exact" : diff < 0 ? "early" : "late"}).`);
        set("rol-key-truth", "Measured RUL");
        get("rol-key-nb11").hidden = modelSel.value === "Notebook 11";
      }

      const truthArr = isCens ? trace.minSurvivingRul : trace.observed;
      const bandAll = trace.cycles.map((c, i) => [c, trace.lower90[i], trace.upper90[i]]);
      const bands = [
        {points: bandAll.slice(idx), color: predicted, alpha: 0.07},
        {points: bandAll.slice(0, idx + 1), color: predicted, alpha: 0.18},
      ];
      const predPts = trace.cycles.map((c, i) => [c, predSeries[i]]);
      const truthPts = trace.cycles.map((c, i) => [c, truthArr[i]]);
      const series = [
        {points: predPts.slice(idx), color: predicted, alpha: 0.30, thin: true},
        {points: truthPts.slice(idx), color: measured, dash: isCens ? [5, 4] : [], alpha: 0.35, thin: true},
        {points: predPts.slice(0, idx + 1), color: predicted},
        {points: truthPts.slice(0, idx + 1), color: measured, dash: isCens ? [5, 4] : []},
      ];
      const dots = [{y: truthArr[idx], color: measured}, {y: pred, color: predicted}];
      if (!isCens && modelSel.value !== "Notebook 11" && trace.models["Notebook 11"]) {
        const nbPts = trace.cycles.map((c, i) => [c, trace.models["Notebook 11"][i]]);
        series.splice(2, 0, {points: nbPts.slice(0, idx + 1), color: recorded, dash: [4, 3], thin: true});
        dots.push({y: trace.models["Notebook 11"][idx], color: recorded});
      }
      const nbVals = (!isCens && modelSel.value !== "Notebook 11" && trace.models["Notebook 11"]) ? trace.models["Notebook 11"] : [];
      const xMin = trace.cycles[0], xMax = Math.max(xMin + 10, trace.cycles.at(-1));
      const yMax = Math.max(10, ...bandAll.map(b => b[2]), ...truthArr, ...predPts.map(p => p[1]), ...nbVals);
      show({
        series, bands,
        xRange: [xMin, xMax], yRange: [0, Math.ceil(yMax * 1.05)],
        markers: [{x: cycle, color: muted, dots}],
        xLabel: "Issue cycle", yLabel: "Remaining life (cycles)",
      });
      set("rol-context", isCens
        ? `At cycle ${cycle}, Fold 5 had not trained on 2C battery-4; the Hybrid conformal band brackets remaining life without claiming an observed failure.`
        : `Cycle ${cycle} of ${trace.eol} · Hybrid 90% CI width is ${format(trace.upper90[idx] - trace.lower90[idx], 1)} cycles.`);

      const stageRow = rolling.metrics.find(m => m.stage === stageSel.value && m.cohort === cohortSel.value) || rolling.metrics[0];
      set("rol-stage-cohort", `${stageRow.cells} verified batteries · ${stageRow.rows} rolling checkpoints (${stageRow.stage})`);
      const stageModelKey = stageRow.models[modelSel.value] !== undefined ? modelSel.value : "Hybrid PI-Transformer";
      set("rol-stage-mae", cycles(stageRow.models[stageModelKey]));
      set("rol-stage-cov", percentage(stageRow.cov90));
      const sortedModels = Object.entries(stageRow.models).sort((a, b) => a[1] - b[1]);
      rows("rol-model-comparison", sortedModels.map(([name, maeVal]) => [name, cycles(maeVal)]));
      Array.from(get("rol-model-comparison").rows).forEach((r, i) => {
        r.classList.toggle("dl-selected", sortedModels[i][0] === stageModelKey);
      });
      const hyb = stageRow.models["Hybrid PI-Transformer"], nb = stageRow.models["Notebook 11"];
      const verifiedCells = Object.values(rolling.cells).filter(c => c.status === "observed");
      const stageMax = mName => Math.max(...verifiedCells.flatMap(c =>
        c.cycles.map((cyc, i) => {
          const okCohort = cohortSel.value === "All" || c.batch === cohortSel.value;
          const okStage = stageRow.stage.startsWith("Overall") ? true
            : stageRow.stage.startsWith("Early") ? (cyc >= 50 && cyc <= 90)
            : stageRow.stage.startsWith("Mid-Life") ? (cyc >= 100 && cyc <= 180)
            : stageRow.stage.startsWith("Knee") ? (c.soh[i] <= 88.0)
            : (c.observed[i] <= 50.0);
          return okCohort && okStage ? Math.abs(c.models[mName][i] - c.observed[i]) : 0;
        })
      ));
      set("rol-stage-note", `In ${stageRow.stage} (${stageRow.cohort}), Hybrid PI-Transformer averages ${cycles(hyb)} (max ${cycles(stageMax("Hybrid PI-Transformer"))}) vs Notebook 11 at ${cycles(nb)} (max ${cycles(stageMax("Notebook 11"))}) with ${format(stageRow.cov90, 1)}% CI coverage.`);
    }

    const cens = rolling.cells[rolling.censoredCell];
    const censPredEols = cens.models["Hybrid PI-Transformer"].map((r, i) => cens.cycles[i] + r);
    const minPredEol = Math.min(...censPredEols), maxPredEol = Math.max(...censPredEols);
    const lastIdx = cens.cycles.length - 1;
    set("rol-censored-summary", `${names(rolling.censoredCell)} ran through cycle ${cens.lastObs} ending at ${percentage(cens.lastSoh)} SOH without crossing 80%. ` +
      `Across 35 held-out Fold-5 rolling checkpoints (cycles 50–390), Hybrid PI-Transformer predicted EOL between ${format(minPredEol, 1)} and ${format(maxPredEol, 1)} cycles, ` +
      `finishing at cycle 390 with predicted EOL ${format(cens.cycles[lastIdx] + cens.models["Hybrid PI-Transformer"][lastIdx], 1)} (90% CI ${format(cens.cycles[lastIdx] + cens.lower90[lastIdx], 1)}–${format(cens.cycles[lastIdx] + cens.upper90[lastIdx], 1)}).`);

    syncModels();
    syncSlider(false);
    const stop = play("rol-play", "dl-rolling-panel", first => {
      const current = Number(slider.value), end = Number(slider.max);
      slider.value = String(first && current === end ? 0 : Math.min(end, current + 1));
      render();
      return Number(slider.value) < end;
    }, 180);

    batSel.addEventListener("change", () => { stop(); syncModels(); syncSlider(false); render(); });
    modelSel.addEventListener("change", () => { stop(); render(); });
    [stageSel, cohortSel].forEach(c => c.addEventListener("change", render));
    slider.addEventListener("input", () => { stop(); render(); });
    get("rol-inspect-censored").addEventListener("click", () => {
      stop();
      batSel.value = rolling.censoredCell;
      syncModels();
      syncSlider(true);
      render();
      get("rol-life-title").scrollIntoView({block: "nearest"});
    });
    render();
    get("dl-rolling-panel").addEventListener("study-show", render);
  }

  function multiprotocolView(mp) {
    const show = chart("mp-chart");
    const batchSel = get("mp-batch"), cycleSel = get("mp-cycle");
    const modelSel = get("mp-model"), recSel = get("mp-record");
    const recKey = r => `${r.cell}@${r.cycle}`;
    let activeFiltered = [];

    select("mp-batch", mp.batches, "All", b => b === "All" ? "All 5 protocols (46 cells)" : b);
    select("mp-model", mp.models, "Hybrid PI-Transformer");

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
      set("mp-vs-median", `Protocol Median baseline: ${cycles(medMae)} (${delta >= 0 ? "saves " : "adds "}${format(Math.abs(delta), 1)} cycles).`);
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
        (showCi ? ` (90% CI ${format(picked.lower90, 1)}–${format(picked.upper90, 1)}).` : ".") + " Click any point to inspect.");

      const protOrder = ["2C", "3C", "R2.5", "R3", "RW", "All"];
      rows("mp-protocol-table", protOrder.map(p => {
        const mRow = mp.metrics.find(m => m.protocol === p && m.model === modelName);
        const baseRow = mp.metrics.find(m => m.protocol === p && m.model === "Protocol Median");
        return [p === "All" ? "All" : p, String(mRow.cells), format(mRow.mae), format(mRow.max, 1), format(baseRow.mae), percentage(mRow.mape)];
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
      const {trace, index} = curve();
      const cycle = trace.cycles[index], prediction = trace.predictions[selectedModel.value];
      const metric = soh.metrics[selectedModel.value][windowChoice.value];
      set("soh-position", `Cycle ${cycle}`);
      slider.setAttribute("aria-valuetext", `Cycle ${cycle}`);
      const fold = trace.fold.replace(/^fold_/, "");
      set("soh-rate", `${names(selectedBattery.value)} · Test fold ${fold}`);
      set("soh-measured", percentage(trace.measured[index]));
      set("soh-predicted", percentage(prediction[index]));
      set("soh-error", pp(Math.abs(trace.measured[index] - prediction[index])));
      set("soh-cohort", `${metric.cells} batteries across ${soh.foldCount} test folds · ${metric.rows.toLocaleString("en")} scored cycles`);
      set("soh-mae", pp(metric.mae));
      set("soh-max", pp(metric.max));
      const quality = trace.flags[cycle]
        ? "The discharge audit flagged the measurement at this cycle."
        : trace.chargeFlags.includes(cycle) ? "This charge was unusually different from the preceding charges."
        : trace.phaseConflicts.includes(cycle) ? "The constant-current and constant-voltage charge signals disagreed."
        : "Recorded current-SOH estimate from charging data.";
      set("soh-quality", quality);
      const series = [];
      [[trace.measured, measured], [prediction, predicted]].forEach(([values, color]) => {
        const points = trace.cycles.map((x, i) => [x, values[i]]);
        series.push({points: points.slice(index), color, alpha: 0.30, thin: true});
        series.push({points: points.slice(0, index + 1), color});
      });
      show({series, xRange: [0, Math.ceil(trace.cycles.at(-1) / 10) * 10],
        yRange: range(series, [80]), horizontal: [80],
        markers: [{x: cycle, color: muted, dots: [{y: trace.measured[index], color: measured},
          {y: prediction[index], color: predicted}]}]});
      modelRows("soh-model-comparison", Object.entries(soh.models).map(([key, model]) =>
        ({model, ...soh.metrics[key][windowChoice.value]})).sort((a, b) => a.mae - b.mae), soh.models[selectedModel.value], pp);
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
    select("soh-model", Object.keys(soh.models), flagship, key => soh.models[key]);
    const stop = play("soh-play", "dl-soh-panel", first => {
      const current = Number(slider.value), end = Number(slider.max);
      slider.value = String(first && current === end ? 0 : Math.min(end, current + 3));
      render();
      return Number(slider.value) < end;
    }, 100);
    [selectedBattery, selectedModel, windowChoice].forEach(control =>
      control.addEventListener("change", () => { stop(); jump(); }));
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
      const original = soh.metrics[flagship].full, sensitivity = soh.evidence.sensitivity;
      set("soh-sensitivity", `The full V4 result includes the flagged label. Omitting flagged labels in a sensitivity check changes the maximum from ${pp(original.max)} to ${pp(sensitivity.max)} and the MAE from ${format(original.mae, 4)} to ${format(sensitivity.mae, 4)} pp.`);
      get("soh-flag-case").addEventListener("click", () => {
        stop();
        selectedModel.value = flagship;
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
      set("soh-conflicts", `V4 averaged ${pp(conflict.mae)} across the ${conflict.rows} cycles with conflicting charge phases, compared with ${pp(soh.metrics[flagship].full.mae)} across the full benchmark.`);
    }
    jump(audited[0]?.cycle);
    get("dl-soh-panel").addEventListener("study-show", render);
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
    tabs("dl-tabs");
  } catch (error) {
    get("dl-status").hidden = false;
    set("dl-status", "The saved benchmark could not be loaded. Rebuild the simulation data and reopen this page.");
    console.error(error);
  }
})();
