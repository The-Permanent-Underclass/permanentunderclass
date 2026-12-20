// Local teaching examples. The control for each part is independent of the
// simulated arrivals. No participant data, remote execution or storage.
"use strict";

const jobs = {
  inference: {
    expected: [[2, -1], [3, 1, 3, -4]],
    calculate() {
      const scores = rows => rows.map(([x, y]) => 2 * x - y);
      return [scores([[1, 0], [0, 1]]), scores([[2, 1], [1, 1], [1, -1], [-1, 2]])];
    },
    result(scores) {
      return "Token " + scores.indexOf(Math.max(...scores));
    },
    changed: "The last score should be −4. Token 2 would still win, but one wrong score invalidates the step.",
    missing: "Four scores are missing. Your computer can’t choose a token.",
    success: "All six scores match. Token 2 is the first with the highest score.",
  },
  training: {
    expected: [[-2], [-4]],
    calculate() {
      const weight = 1;
      return [[1, 3], [2, 4]].map(([x, target]) => [x * (weight * x - target)]);
    },
    result([a, b]) {
      return "Weight " + (1 - (a + b) / 2 / 3);
    },
    changed: "The second gradient should be −4. The original weight stays at 1.",
    missing: "A gradient is missing. The original weight stays at 1.",
    success: "Both gradients match. The update moves the weight from 1 to 2.",
  },
  compute: {
    expected: [[2], [6]],
    calculate() {
      return [[3 + (-1)], [4 + 2]];
    },
    result([a, b]) {
      return "Sum " + (a + b);
    },
    changed: "The second part should be 6. Returning a total would give a wrong answer.",
    missing: "The second pair is missing. A partial sum can’t stand in for the total.",
    success: "Each pair matches its expected sum. All four inputs are accounted for.",
  },
};

const byId = id => document.getElementById(id);
const switcher = document.querySelector(".switcher");
const bench = document.querySelector(".bench");
const scenario = byId("scenario");
const format = values => values ? values.join(",  ").replaceAll("-", "−") : "No response";

let selectedJob = "inference";

function evaluate() {
  const job = jobs[selectedJob];
  const parts = job.calculate();
  if (scenario.value === "missing") parts[1] = null;
  if (scenario.value === "changed") parts[1][parts[1].length - 1] -= 1;
  const valid = job.expected.every((expected, i) =>
    parts[i] && parts[i].length === expected.length &&
    expected.every((n, j) => parts[i][j] === n)
  );
  byId("part-a").textContent = format(parts[0]);
  byId("part-b").textContent = format(parts[1]);
  byId("answer").textContent = valid ? job.result(parts.flat()) : "Refused";
  byId("reason").textContent = valid ? job.success : parts[1] ? job.changed : job.missing;
  bench.classList.toggle("refused", !valid);
}

function showJob() {
  const id = location.hash.slice(1);
  if (Object.hasOwn(jobs, id)) selectedJob = id;
  else if (!id) selectedJob = "inference";
  for (const link of switcher.querySelectorAll("a")) {
    const selected = link.hash === "#" + selectedJob;
    if (selected) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
    byId(link.hash.slice(1)).hidden = !selected;
  }
  evaluate();
}

scenario.addEventListener("change", evaluate);
window.addEventListener("hashchange", showJob);
showJob();
bench.hidden = false;
