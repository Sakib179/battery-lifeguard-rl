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

  function chart(id) {
    const canvas = get(id);
    let model;
    function draw() {
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (!model || !width || !height) return;
      const scale = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      const ctx = canvas.getContext("2d");
      ctx.scale(scale, scale);
      const left = 48, right = width - 20, top = 18, bottom = height - 42;
      const {series, xRange, yRange, horizontal = [], markers = [], precision = 0} = model;
      const x = value => left + (value - xRange[0]) / (xRange[1] - xRange[0]) * (right - left);
      const y = value => bottom - (value - yRange[0]) / (yRange[1] - yRange[0]) * (bottom - top);
      const rows = 4, columns = width < 460 ? 3 : 6;
      ctx.font = "12px system-ui";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= rows; i++) {
        const value = yRange[0] + i * (yRange[1] - yRange[0]) / rows;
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
        const value = xRange[0] + i * (xRange[1] - xRange[0]) / columns;
        ctx.fillText(Math.round(value), x(value), bottom + 12);
      }
      ctx.fillText("Cycle", (left + right) / 2, height - 11);
      ctx.save();
      ctx.translate(10, (top + bottom) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("SOH (%)", 0, 0);
      ctx.restore();
      ctx.save();
      ctx.beginPath();
      ctx.rect(left - 2, top - 2, right - left + 4, bottom - top + 4);
      ctx.clip();
      horizontal.forEach(value => {
        ctx.strokeStyle = "#66788a";
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(left, y(value));
        ctx.lineTo(right, y(value));
        ctx.stroke();
      });
      for (const line of series) {
        ctx.strokeStyle = ctx.fillStyle = line.color;
        ctx.lineWidth = line.thin ? 1.35 : 2;
        ctx.setLineDash(line.dash || []);
        ctx.globalAlpha = line.alpha ?? 1;
        ctx.beginPath();
        line.points.forEach(([cycle, soh], i) => {
          if (i === 0) ctx.moveTo(x(cycle), y(soh));
          else ctx.lineTo(x(cycle), y(soh));
        });
        ctx.stroke();
        if (line.points.length === 1) {
          ctx.beginPath();
          ctx.arc(x(line.points[0][0]), y(line.points[0][1]), 3, 0, Math.PI * 2);
          ctx.fill();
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
    return next => { model = next; draw(); };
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

  function rulView(rul, cells) {
    const show = chart("rul-chart");
    const showPeer = chart("rul-peer-chart");
    const protocol = get("rul-protocol"), anchor = get("rul-cycle");
    const selectedBattery = get("rul-battery"), selectedModel = get("rul-model");
    set("rul-cohort", `Fixed test set of ${rul.cells.length} batteries at cycles 50 and 100.`);
    function updateModels() {
      const models = [...new Set(rul.records.filter(row => row.protocol === protocol.value).map(row => row.model))];
      const preferred = protocol.value === "completed_history" ? ensemble : "Notebook 11";
      select("rul-model", models.sort((a, b) => a === preferred ? -1 : b === preferred ? 1 : a.localeCompare(b)), preferred);
    }
    function render() {
      const cycle = Number(anchor.value);
      const group = rul.records.filter(row => row.cycle === cycle && row.protocol === protocol.value);
      const picked = group.filter(row => row.model === selectedModel.value);
      const row = picked.find(item => item.cell === selectedBattery.value);
      const cohort = picked.map(item => ({...item, error: Math.abs(item.predicted - item.observed)}))
        .sort((a, b) => b.error - a.error);
      const total = cohort.reduce((sum, item) => sum + item.error, 0);
      const worst = cohort[0];
      const trace = cells[row.cell];
      const full = trace.cycles.map((cycle, index) => [cycle, trace.measured[index]]);
      const prefix = full.filter(point => point[0] < cycle);
      const outcome = get("rul-outcome").checked;
      const series = [{points: prefix, color: measured}];
      if (outcome) series.push({points: full.filter(point => point[0] >= cycle - 1), color: later, dash: [5, 4]});
      const forecastEol = cycle + row.predicted;
      const markers = [{x: cycle, color: muted, dash: [3, 4]}, {x: forecastEol, color: predicted, dash: [5, 3]}];
      if (outcome) markers.push({x: row.eol, color: recorded});
      const xMax = Math.ceil(Math.max(forecastEol, outcome ? full.at(-1)[0] : cycle) / 10) * 10;
      show({series, xRange: [0, xMax], yRange: range(series, [80]), horizontal: [80], markers});

      const difference = row.predicted - row.observed;
      set("rul-measured", cycles(row.observed));
      set("rul-predicted", cycles(row.predicted));
      set("rul-error", cycles(Math.abs(difference)));
      set("rul-direction", Math.abs(difference) < 0.005 ? "Forecast matched the measured end of life." :
        difference < 0 ? "Forecast was too early." : "Forecast was too late.");
      const currentCharge = protocol.value === "current_charge" ? " The current charge was also available." : "";
      set("rul-context", `At cycle ${cycle}, ${cycle - 1} discharges had been observed.${currentCharge} ` +
        `Predicted EOL was cycle ${format(forecastEol)}. Measured EOL was cycle ${row.eol}.`);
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
      const others = (total - worst.error) / (cohort.length - 1);
      set("rul-impact", total ? `${names(worst.cell)} accounts for ${format(worst.error / total * 100, 0)}% of total absolute error. ` +
        `The other three averaged ${cycles(others)}.` : "All four forecasts matched the recorded outcomes.");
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
    }
    select("rul-battery", rul.cells, rul.peer.cells[0], names);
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
    rulView(payload.rul, payload.soh.cells);
    sohView(payload.soh);
    get("dl-study").hidden = false;
    tabs("dl-tabs");
  } catch (error) {
    get("dl-status").hidden = false;
    set("dl-status", "The saved benchmark could not be loaded. Rebuild the simulation data and reopen this page.");
    console.error(error);
  }
})();
