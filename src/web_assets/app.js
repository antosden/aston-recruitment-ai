"use strict";

const byId = (id) => document.getElementById(id);
const labels = {
  strong_match: "Сильное соответствие",
  match: "Соответствие",
  borderline: "Пограничная оценка",
  not_match: "Низкое соответствие",
};
const pages = {
  "/": "screening-page",
  "/card": "card-page",
  "/history": "history-page",
  "/examples": "examples-page",
  "/architecture": "architecture-page",
};
const pairSides = ["candidate", "vacancy"];
const resultsKey = "recruitment-ai:last-result";
const resumeTypes = {
  pdf: "application/pdf",
  docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
};
const percent = new Intl.NumberFormat("ru-RU", {
  style: "percent", maximumFractionDigits: 2,
});
const signed = new Intl.NumberFormat("ru-RU", {
  signDisplay: "always", minimumFractionDigits: 3, maximumFractionDigits: 3,
});
const quantity = new Intl.NumberFormat("ru-RU");
const matchDate = new Intl.DateTimeFormat("ru-RU", {dateStyle: "medium", timeStyle: "short"});
const thresholdModes = {f1: "Основной", strict: "Строгий"};
const resumeFieldLabels = {
  position: "Должность", current_position: "Должность",
  resume: "Профессиональный опыт", resume_text: "Профессиональный опыт", skills: "Навыки",
  experience_years: "Опыт, лет", experience_months: "Опыт, месяцев",
  grade: "Грейд", grade_self_reported: "Грейд", english: "Английский", english_level: "Английский",
  city: "Город", work_format: "Формат", desired_format: "Формат",
  salary_krub: "Ожидания, тыс. ₽", desired_salary: "Ожидаемая зарплата", salary_currency: "Валюта",
};
const vacancyFieldLabels = {
  title: "Название", description: "Описание", required_skills: "Обязательные навыки",
  nice_to_have_skills: "Желательные навыки", experience_years: "Минимальный опыт, лет",
  grade: "Грейд", english: "Английский", city: "Город", work_format: "Формат",
  salary_from: "Зарплата от, тыс. ₽", salary_to: "Зарплата до, тыс. ₽",
};
const friendlyUnknown = (value) => value === "unknown" ? "Нет данных" : value;

let activeCard = null;
let activeMatchId = null;
let lastMatchId = null;
let archiveRequest = null;
let historyCursor = null;
let historyBusy = false;
let catalogReady = false;
let localLlm = false;
let evaluating = false;
let resumeUpload = null;
let originalResume = null;
let chat = {id: null, turns: [], pending: false};

function pagePath() {
  return Object.hasOwn(pages, window.location.pathname) ? window.location.pathname : "/";
}

function cardUrl(matchId) {
  return "/card?" + new URLSearchParams({match: matchId});
}

function visibleMatchId() {
  return pagePath() === "/card" ? new URLSearchParams(window.location.search).get("match") || lastMatchId : null;
}

function showPage(moveFocus = false) {
  byId("chat-reader").close();
  const path = pagePath();
  for (const [url, id] of Object.entries(pages)) {
    byId(id).hidden = url !== path;
  }
  for (const link of document.querySelectorAll(".navigation a")) {
    if (link.pathname === path) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  const heading = byId(pages[path]).querySelector("h1");
  document.title = heading.textContent + " — Recruitment AI";
  if (moveFocus) {
    heading.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  if (path === "/card") {
    const id = visibleMatchId();
    if (id && id !== activeMatchId) {
      openArchivedMatch(id);
    } else {
      byId("card-empty").hidden = Boolean(activeCard);
      byId("card-layout").hidden = !activeCard;
      setStatus("card-load-status", "");
    }
  } else if (archiveRequest) {
    archiveRequest.controller.abort();
    archiveRequest = null;
  }
  if (path === "/history") loadHistory();
}

function navigate(path) {
  if (window.location.pathname + window.location.search !== path || window.location.hash) {
    window.history.pushState(null, "", path);
  }
  showPage(true);
}

function setStatus(id, message, isError = false) {
  const status = byId(id);
  status.textContent = message;
  status.dataset.error = isError;
  status.hidden = !message;
}

function renderFactors(key, factors, scale) {
  const list = byId(key);
  list.replaceChildren();
  if (!factors.length) {
    const empty = document.createElement("li");
    empty.textContent = "Нет вкладов этого знака.";
    list.append(empty);
    return;
  }
  for (const factor of factors) {
    const item = document.createElement("li");
    const value = document.createElement("div");
    value.className = "factor-value";
    const contribution = document.createElement("span");
    contribution.className = "contribution";
    contribution.textContent = signed.format(factor.shap);
    const track = document.createElement("span");
    track.className = "factor-track";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = "factor-bar";
    bar.style.width = (Math.abs(factor.shap) / scale * 100) + "%";
    track.append(bar);
    value.append(contribution, track);
    const summary = document.createElement("p");
    summary.className = "factor-summary";
    summary.textContent = factor.summary;
    item.append(value, summary);
    list.append(item);
  }
}

function renderCard(card) {
  byId("pair-meta").textContent = card.candidate_id + " / " + card.vacancy_id;
  byId("vacancy-title").textContent = friendlyUnknown(card.vacancy_title);
  byId("score").textContent = percent.format(card.score);
  byId("meter").value = card.score;
  const ring = byId("score-ring");
  ring.style.setProperty("--score-progress", (card.score * 100) + "%");
  ring.dataset.tone = card.decision;
  byId("decision").textContent = labels[card.decision];
  byId("threshold-value").textContent = "Порог " + percent.format(card.threshold);
  byId("recommendation").textContent = card.recommendation;
  byId("skills").replaceChildren(...card.missing_skills.map((skill) => {
    const item = document.createElement("li");
    item.textContent = skill;
    return item;
  }));
  byId("skills-empty").hidden = card.missing_skills.length > 0;
  byId("salary").textContent = friendlyUnknown(card.salary_note);
  byId("source").textContent = card.generated_by === "llm" ? "Карточка LLM" : "Локальная карточка";
  const factors = [...card.strengths, ...card.risks];
  const scale = Math.max(...factors.map((factor) => Math.abs(factor.shap)), Number.EPSILON);
  renderFactors("strengths", card.strengths, scale);
  renderFactors("risks", card.risks, scale);
}


function updateChat() {
  byId("chat-workspace").hidden = !chat.id;
  const unavailable = byId("chat-unavailable");
  unavailable.hidden = Boolean(chat.id);
  unavailable.textContent = localLlm ? "Повторите оценку, чтобы открыть чат для этой пары."
    : "Для чата нужен запуск с локальной LLM.";
  byId("chat-send").disabled = chat.pending;
  byId("chat-question").readOnly = chat.pending;
  for (const button of byId("chat-suggestions").querySelectorAll("button")) {
    button.disabled = chat.pending;
  }
}

function showResult(result) {
  activeCard = result.card;
  activeMatchId = result.saved?.id || null;
  renderCard(activeCard);
  renderSavedResult(result.saved);
  chat = {id: result.chat_id || null, turns: [], pending: false};
  byId("chat-messages").replaceChildren();
  byId("chat-messages").hidden = true;
  byId("chat-suggestions").hidden = false;
  byId("chat-form").reset();
  setStatus("chat-status", "");
  updateChat();
  const note = result.mode === "custom"
    ? "Оценка на ваших данных экспериментальная. Модель обучена на синтетических откликах."
    : result.notice || "";
  setStatus("card-notice", note);
  setStatus("card-load-status", "");
  byId("card-empty").hidden = true;
  byId("card-layout").hidden = false;
}

function renderSavedFields(id, fields, fieldLabels) {
  const list = byId(id);
  list.replaceChildren();
  for (const [key, label] of Object.entries(fieldLabels)) {
    const value = fields[key];
    if (value === undefined || value === null || value === "" || value === "unknown") continue;
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    list.append(term, description);
  }
}

function renderSavedResult(saved) {
  byId("saved-result").hidden = !saved;
  byId("saved-inputs").open = false;
  const original = byId("download-original");
  original.hidden = !saved?.resume.original_filename;
  original.removeAttribute("href");
  if (!saved) return;
  const metadata = byId("saved-result-meta");
  metadata.textContent = matchDate.format(new Date(saved.created_at)) + " · " +
    thresholdModes[saved.threshold_mode] + " порог · Модель " + saved.model_version.slice(0, 12);
  metadata.title = saved.model_version;
  original.title = saved.resume.original_filename || "";
  if (!original.hidden) original.href = "/api/history/" + encodeURIComponent(saved.id) + "/resume";
  for (const side of ["resume", "vacancy"]) {
    const version = byId("saved-" + side + "-version");
    version.textContent = "Версия " + saved[side].version_id.slice(0, 8);
    version.title = saved[side].version_id;
  }
  renderSavedFields("saved-resume-fields", saved.resume.fields, resumeFieldLabels);
  renderSavedFields("saved-vacancy-fields", saved.vacancy.fields, vacancyFieldLabels);
}

function rememberResult(result) {
  lastMatchId = result.saved?.id || null;
  try {
    window.sessionStorage.setItem(resultsKey, JSON.stringify(lastMatchId ? {matchId: lastMatchId} : result));
  } catch {
    // The card remains accessible in this tab or from the archive.
  }
}

function restoreResult() {
  try {
    const saved = JSON.parse(window.sessionStorage.getItem(resultsKey));
    if (typeof saved?.matchId === "string") {
      lastMatchId = saved.matchId;
      return;
    }
    const card = saved?.card;
    if (card?.schema_version === "1.0" && Object.hasOwn(labels, card.decision) &&
        Array.isArray(card.strengths) && Array.isArray(card.risks) && Array.isArray(card.missing_skills)) {
      showResult(saved);
    }
  } catch {
    // The result view also works in sessions where browser storage is unavailable.
  }
}

async function openArchivedMatch(id) {
  if (archiveRequest?.id === id) return;
  archiveRequest?.controller.abort();
  const request = {id, controller: new AbortController()};
  archiveRequest = request;
  byId("card-empty").hidden = true;
  byId("card-layout").hidden = true;
  setStatus("card-load-status", "Открываем сохранённую оценку…");
  try {
    const response = await fetch("/api/history/" + encodeURIComponent(id), {signal: request.controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Не удалось открыть карточку.");
    if (archiveRequest !== request || visibleMatchId() !== id) return;
    showResult(data);
    rememberResult(data);
  } catch (error) {
    if (archiveRequest === request && visibleMatchId() === id) {
      setStatus("card-load-status", error instanceof TypeError || error instanceof SyntaxError
        ? "Не удалось получить карточку из истории." : error.message, true);
    }
  } finally {
    if (archiveRequest === request) archiveRequest = null;
  }
}

function renderHistoryItem(item) {
  const entry = document.createElement("article");
  entry.className = "panel history-item";
  const pair = document.createElement("div");
  const title = document.createElement("h2");
  title.textContent = friendlyUnknown(item.vacancy_title);
  const candidate = document.createElement("p");
  candidate.textContent = (item.candidate_position || "Кандидат") + " · " + item.candidate_id;
  pair.append(title, candidate);
  const result = document.createElement("div");
  const score = document.createElement("strong");
  score.textContent = percent.format(item.score);
  const decision = document.createElement("p");
  decision.textContent = labels[item.decision] || item.decision;
  result.append(score, decision);
  const meta = document.createElement("div");
  const date = document.createElement("time");
  date.dateTime = item.created_at;
  date.textContent = matchDate.format(new Date(item.created_at));
  const threshold = document.createElement("p");
  threshold.textContent = thresholdModes[item.threshold_mode] + " порог " + percent.format(item.threshold);
  meta.append(date, threshold);
  const link = document.createElement("a");
  link.className = "secondary";
  link.href = cardUrl(item.id);
  link.setAttribute("data-page", "");
  link.setAttribute("aria-label", "Открыть оценку " + item.candidate_id + " для " + item.vacancy_title);
  link.textContent = "Открыть";
  entry.append(pair, result, meta, link);
  return entry;
}

async function loadHistory(before = null) {
  if (historyBusy) return;
  historyBusy = true;
  const list = byId("history-list");
  const more = byId("history-more");
  if (!before) {
    list.replaceChildren();
    more.hidden = true;
  }
  more.disabled = true;
  setStatus("history-status", "Загружаем историю…");
  try {
    const response = await fetch("/api/history" + (before ? "?" + new URLSearchParams({before}) : ""));
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Не удалось открыть историю.");
    list.append(...data.items.map(renderHistoryItem));
    historyCursor = data.next_cursor;
    more.hidden = !historyCursor;
    setStatus("history-status", list.childElementCount ? "" : "Здесь появятся новые оценки.");
  } catch (error) {
    setStatus("history-status", error instanceof TypeError || error instanceof SyntaxError
      ? "Не удалось загрузить историю оценок." : error.message, true);
  } finally {
    historyBusy = false;
    more.disabled = false;
  }
}

function sourceFor(side) {
  return byId("pair-form").elements.namedItem(side + "_source").value;
}

function updateControls() {
  for (const side of pairSides) {
    const fromCatalog = sourceFor(side) === "catalog";
    const catalogFields = byId(side + "-catalog-fields");
    const customFields = byId(side + "-custom-fields");
    catalogFields.hidden = catalogFields.disabled = !fromCatalog;
    customFields.hidden = fromCatalog;
    customFields.disabled = fromCatalog || (side === "candidate" && Boolean(resumeUpload));
  }
  const sources = pairSides.map(sourceFor);
  const needsCatalog = sources.includes("catalog");
  byId("catalog-status").hidden = catalogReady || !needsCatalog;
  byId("custom-note").hidden = !sources.includes("custom");
  byId("submit").disabled = evaluating || Boolean(resumeUpload) || (needsCatalog && !catalogReady);
  byId("resume-upload").hidden = !localLlm;
  byId("resume-manual-hint").hidden = localLlm;
  byId("resume-file").disabled = evaluating;
  for (const control of document.querySelectorAll(".mode-switch input, #example-list button")) {
    control.disabled = evaluating;
  }
}

const interviewHeading = /^(Техническое интервью|Дополнительные навыки|Что ещё уточнить):?$/m;

function renderInterviewPlan(text) {
  const plan = document.createElement("div");
  plan.className = "interview-plan";
  for (const line of text.split("\n").map((part) => part.trim()).filter(Boolean)) {
    if (line.startsWith("• ")) {
      if (plan.lastElementChild?.tagName !== "UL") plan.append(document.createElement("ul"));
      const item = document.createElement("li");
      item.textContent = line.slice(2);
      plan.lastElementChild.append(item);
      continue;
    }
    const tag = interviewHeading.test(line) ? "h3" : /^\d+\.\s/.test(line) ? "h4" : "p";
    const block = document.createElement(tag);
    if (line.startsWith("В ответе ищите")) block.className = "interview-guide";
    block.textContent = line;
    plan.append(block);
  }
  return plan;
}

function openInterviewPlan(plan, text) {
  const reader = byId("chat-reader");
  const body = byId("chat-reader-body");
  const copy = byId("chat-copy");
  body.replaceChildren(plan.cloneNode(true));
  setStatus("chat-copy-status", "");
  copy.hidden = !navigator.clipboard;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus("chat-copy-status", "План скопирован.");
    } catch {
      setStatus("chat-copy-status", "Выделите текст плана и скопируйте вручную.", true);
    }
  };
  reader.onclose = () => {
    copy.onclick = null;
    body.replaceChildren();
  };
  reader.showModal();
  body.scrollTop = 0;
}

function addChatMessage(text, fromRecruiter, sources = [], generatedBy = "llm") {
  const bubble = document.createElement("article");
  bubble.className = fromRecruiter ? "chat-message question" : "chat-message";
  const caption = document.createElement("p");
  caption.className = "chat-author";
  caption.textContent = fromRecruiter ? "Вы" : generatedBy === "card" ? "Данные карточки" : "LLM";
  bubble.append(caption);
  if (!fromRecruiter && interviewHeading.test(text)) {
    caption.textContent = generatedBy === "llm" ? "План с вопросом Qwen" : "План по карточке";
    const plan = renderInterviewPlan(text);
    const expand = document.createElement("button");
    expand.type = "button";
    expand.className = "chat-expand";
    expand.textContent = "Развернуть план";
    expand.setAttribute("aria-haspopup", "dialog");
    expand.addEventListener("click", () => openInterviewPlan(plan, text));
    caption.append(expand);
    bubble.append(plan);
  } else {
    const message = document.createElement("p");
    message.className = "chat-text";
    message.textContent = text;
    bubble.append(message);
  }
  if (sources.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "На чём основан ответ";
    const list = document.createElement("ul");
    for (const source of sources) {
      const item = document.createElement("li");
      item.textContent = source.label + " — " + source.text;
      list.append(item);
    }
    details.append(summary, list);
    bubble.append(details);
  }
  const messages = byId("chat-messages");
  messages.hidden = false;
  messages.append(bubble);
  if (!fromRecruiter && bubble.offsetHeight > messages.clientHeight) {
    messages.scrollTop += bubble.getBoundingClientRect().top - messages.getBoundingClientRect().top;
  } else {
    messages.scrollTop = messages.scrollHeight;
  }
  return bubble;
}

async function askChat(question) {
  const session = chat;
  if (!question || !session.id || session.pending) return;
  const input = byId("chat-question");
  session.pending = true;
  byId("chat-suggestions").hidden = true;
  input.value = "";
  const pendingMessage = addChatMessage(question, true);
  updateChat();
  setStatus("chat-status", "LLM готовит ответ…");
  try {
    const response = await fetch("/api/card/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({chat_id: session.id, question, history: session.turns}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Ответ не получен.");
    if (chat !== session) return;
    addChatMessage(data.answer, false, data.sources, data.generated_by);
    session.turns = [...session.turns, {question}].slice(-3);
    setStatus("chat-status", "");
  } catch (error) {
    if (chat !== session) return;
    pendingMessage.remove();
    byId("chat-messages").hidden = session.turns.length === 0;
    byId("chat-suggestions").hidden = session.turns.length !== 0;
    input.value = question;
    setStatus("chat-status", error instanceof TypeError || error instanceof SyntaxError
      ? "Сервис недоступен. Повторите отправку." : error.message, true);
  } finally {
    if (chat === session) {
      session.pending = false;
      updateChat();
    }
  }
}

async function uploadResume(file) {
  const type = resumeTypes[file.name.split(".").at(-1).toLowerCase()];
  if (!type || file.size === 0 || file.size > 8 * 1024 * 1024) {
    setStatus("resume-status", "Выберите файл DOCX или PDF размером до 8 МБ.", true);
    return;
  }
  const controller = new AbortController();
  resumeUpload = controller;
  updateControls();
  setStatus("resume-status", "LLM извлекает данные из резюме…");
  try {
    const response = await fetch("/api/resume/extract", {
      method: "POST",
      headers: {"Content-Type": type, "X-Resume-Name": encodeURIComponent(file.name)},
      body: file,
      signal: controller.signal,
    });
    const data = await response.json();
    if (resumeUpload !== controller) return;
    if (!response.ok) throw new Error(data.error || "Не удалось разобрать резюме.");
    setResumeAttachment(data.original || null);
    const fields = byId("candidate-custom-fields");
    for (const field of fields.elements) {
      if (field.name.startsWith("candidate.")) {
        field.value = data.candidate[field.name.split(".")[1]] ?? "";
      }
    }
    const missing = !data.candidate.position || !data.candidate.resume;
    const review = missing ? "Дополните должность и профессиональный опыт, чтобы рассчитать оценку."
      : "Проверьте заполненные поля и нажмите «Оценить отклик».";
    const limited = data.truncated || data.unread_pages ? " Удалось обработать часть текста." : "";
    const source = data.ocr_used ? "Скан распознан. " : "";
    setStatus("resume-status", source + review + limited);
  } catch (error) {
    if (resumeUpload !== controller) return;
    setStatus("resume-status", error instanceof TypeError || error instanceof SyntaxError
      ? "Сервис недоступен. Повторите загрузку." : error.message, true);
  } finally {
    if (resumeUpload === controller) {
      resumeUpload = null;
      updateControls();
    }
  }
}

function setResumeAttachment(original) {
  originalResume = original;
  byId("resume-attachment").hidden = !original;
  byId("resume-filename").textContent = original?.filename || "";
}

async function evaluatePair(payload, mode) {
  if (evaluating) return;
  const origin = pagePath();
  const statusId = origin === "/examples" ? "examples-status" : "screening-status";
  evaluating = true;
  updateControls();
  setStatus(statusId, "Рассчитываем оценку и вклады признаков…");
  try {
    const endpoint = mode === "custom" ? "/api/card/custom" : "/api/card";
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Оценка не получена.");
    const result = {...data, mode: data.mode || mode};
    rememberResult(result);
    if (pagePath() !== "/card" || !new URLSearchParams(window.location.search).has("match")) showResult(result);
    setStatus(statusId, "");
    if (pagePath() === origin) navigate(result.saved ? cardUrl(result.saved.id) : "/card");
    else if (pagePath() === "/history") loadHistory();
  } catch (error) {
    const message = error instanceof TypeError || error instanceof SyntaxError
      ? "Сервис недоступен. Проверьте запуск и повторите оценку." : error.message;
    setStatus(statusId, message, true);
  } finally {
    evaluating = false;
    updateControls();
  }
}

function renderExample(example) {
  const tile = document.createElement("article");
  tile.className = "panel example-tile";
  tile.dataset.tone = example.decision;
  const badge = document.createElement("p");
  badge.className = "example-state";
  badge.textContent = labels[example.decision];
  const title = document.createElement("h2");
  title.textContent = friendlyUnknown(example.vacancy_title);
  const pair = document.createElement("p");
  pair.className = "example-pair";
  pair.textContent = example.candidate_id + " / " + example.vacancy_id;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary";
  button.textContent = "Запустить пример";
  button.setAttribute("aria-label", "Запустить пример: " + labels[example.decision]);
  button.addEventListener("click", () => evaluatePair({
    candidate_id: example.candidate_id, vacancy_id: example.vacancy_id, strict: false,
  }, "catalog"));
  tile.append(badge, title, pair, button);
  return tile;
}

async function loadCatalog() {
  try {
    const response = await fetch("/api/catalog");
    if (!response.ok) throw new Error("Справочники недоступны.");
    const catalog = await response.json();
    localLlm = catalog.local_llm === true;
    byId("history-link").hidden = catalog.archive_enabled !== true;
    byId("candidate-count").textContent = quantity.format(catalog.candidate_ids.length);
    byId("vacancy-count").textContent = quantity.format(catalog.vacancies.length);
    byId("catalog-info").hidden = false;
    const candidateOptions = document.createDocumentFragment();
    for (const id of catalog.candidate_ids) candidateOptions.append(new Option(id, id));
    byId("candidates").append(candidateOptions);
    for (const item of catalog.vacancies) {
      byId("vacancy").append(new Option(item.id + " — " + friendlyUnknown(item.title), item.id));
    }
    const [first] = catalog.examples;
    if (first && !byId("candidate").value) byId("candidate").value = first.candidate_id;
    if (first && !byId("vacancy").value) byId("vacancy").value = first.vacancy_id;
    byId("threshold").options[0].textContent = "Основной (" + percent.format(catalog.thresholds.f1) + ")";
    byId("threshold").options[1].textContent = "Строгий (" + percent.format(catalog.thresholds.strict) + ")";
    byId("example-list").replaceChildren(...catalog.examples.map(renderExample));
    catalogReady = true;
    setStatus("catalog-status", "");
    setStatus("examples-status", first ? "" : "Готовые примеры недоступны. Оцените пару на экране скрининга.");
  } catch {
    setStatus("catalog-status", "Справочник недоступен. Можно заполнить резюме и вакансию вручную.", true);
    setStatus("examples-status", "Примеры недоступны. Обновите страницу после запуска сервиса.", true);
  }
  updateControls();
  updateChat();
}

document.addEventListener("click", (event) => {
  const link = event.target.closest("a[data-page]");
  if (!link || event.defaultPrevented || event.button !== 0 ||
      event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigate(link.pathname + link.search);
});

for (const input of document.querySelectorAll(".mode-switch input")) {
  input.addEventListener("change", () => {
    if (sourceFor("candidate") === "catalog" && resumeUpload) {
      resumeUpload.abort();
      resumeUpload = null;
      setStatus("resume-status", "");
    }
    setStatus("screening-status", "");
    updateControls();
  });
}

byId("resume-file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) uploadResume(file);
});

byId("detach-resume").addEventListener("click", () => {
  setResumeAttachment(null);
  setStatus("resume-status", "Исходный файл отвязан от будущей оценки.");
});

byId("history-more").addEventListener("click", () => loadHistory(historyCursor));

byId("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  askChat(byId("chat-question").value.trim());
});

for (const button of byId("chat-suggestions").querySelectorAll("button")) {
  button.addEventListener("click", () => askChat(button.textContent));
}

byId("pair-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (resumeUpload) return;
  const payload = { strict: byId("threshold").value === "strict" };
  for (const side of pairSides) {
    if (sourceFor(side) === "catalog") {
      payload[side + "_id"] = byId(side).value;
      continue;
    }
    payload[side] = {};
    for (const field of byId(side + "-custom-fields").elements) {
      if (!field.name || !field.value.trim()) continue;
      const key = field.name.split(".")[1];
      payload[side][key] = field.type === "number" ? field.valueAsNumber : field.value.trim();
    }
  }
  if (payload.candidate && originalResume) payload.resume_file_id = originalResume.id;
  evaluatePair(payload, payload.candidate || payload.vacancy ? "custom" : "catalog");
});

byId("download").addEventListener("click", () => {
  if (!activeCard) return;
  const data = JSON.stringify(activeCard, null, 2) + "\n";
  const url = URL.createObjectURL(new Blob([data], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = activeCard.candidate_id + "_" + activeCard.vacancy_id + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const previousSections = { "#screening": "/", "#results": "/card", "#examples": "/examples" };
if (window.location.pathname === "/" && Object.hasOwn(previousSections, window.location.hash)) {
  window.history.replaceState(null, "", previousSections[window.location.hash]);
}
window.addEventListener("popstate", () => showPage(true));
restoreResult();
showPage();
updateControls();
loadCatalog();
