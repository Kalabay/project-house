const comparison = document.querySelector("#comparison")
const decisions = document.querySelector("#decisions")
const historyList = document.querySelector("#history")
const district = document.querySelector("#district")
const filter = document.querySelector("#filter")
const statusLine = document.querySelector("#status")
let results = []
let selected = ""

function element(tag, value, className) {
  const node = document.createElement(tag)
  if (value) node.textContent = value
  if (className) node.className = className
  return node
}

async function api(path, options) {
  const response = await fetch(path, options)
  const data = await response.json()
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Запрос не выполнен")
  return data
}

function card(listing, label, match) {
  const wrapper = element("article", "", "card")
  const photo = element("div", "Нет фото", "photo")
  if (listing.image) {
    const img = element("img")
    img.alt = "Фото квартиры"
    img.referrerPolicy = "no-referrer"
    img.addEventListener("error", () => { photo.textContent = "Фото недоступно" })
    img.src = listing.image
    photo.replaceChildren(img)
  }
  const body = element("div", "", "card-body")
  body.append(element("small", label), element("h3", listing.title || "Без названия"))
  body.append(element("p", [listing.city, listing.district, listing.bedrooms >= 0 ? "Спален: " + listing.bedrooms : "",
    listing.price ? "Цена: " + listing.price : "",
    listing.floor == null ? "" : listing.floor === 0 ? "Уровень земли" : "Этаж над землёй: " + listing.floor].filter(Boolean).join(" · ")))
  if (match) {
    body.append(element("p", match.meters + " м между точками · сходство названий " + Math.round(match.title_similarity * 100) + "%"))
    if (match.floor_gap) body.append(element("p", "В описаниях указаны разные этажи"))
    body.append(element("p", match.image_similarity === null ? "Для сравнения фото нет векторов" :
      "Сходство фото: " + match.image_similarity.toFixed(3).replace(".", ",")))
  }
  wrapper.append(photo, body)
  return wrapper
}

const labels = {duplicate: "Дубль", different: "Разные квартиры", unsure: "Не уверен"}

function show(row, pair) {
  selected = row.id + ":" + (pair ? pair.listing.id : "")
  comparison.replaceChildren(card(row.listing, row.listing.demo ? "Демо · " + (row.listing.city || "Amsterdam") : "На проверке"))
  decisions.replaceChildren()
  if (!pair) {
    statusLine.textContent = "Подозрительных совпадений нет"
    return
  }
  comparison.append(card(pair.listing, "Кандидат · скор " + pair.score.toFixed(5), pair))
  statusLine.textContent = labels[row.labels[pair.listing.id]] || "На проверку модератору"
  for (const [label, caption] of Object.entries(labels)) {
    const button = element("button", caption)
    button.onclick = async () => {
      button.disabled = true
      try {
        await api("/api/feedback", {method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({listing_id:row.id,revision:row.revision,candidate_id:pair.listing.id,label})})
        row.labels[pair.listing.id] = label
        if (selected === row.id + ":" + pair.listing.id) statusLine.textContent = caption
        drawQueue()
      } catch (error) {
        statusLine.textContent = error.message
      } finally {
        button.disabled = false
      }
    }
    decisions.append(button)
  }
}

function drawQueue() {
  const list = []
  const used = new Set()
  const matching = results.filter(row => !row.stale && (!district.value || row.listing.district === district.value)
    && (filter.value === "all" || row.flagged === (filter.value === "flagged")))
  for (const row of matching) {
    const pairs = row.flagged ? row.matches.filter(m => m.score >= row.threshold) : [null]
    for (const pair of pairs) {
      const key = pair ? [row.id, pair.listing.id].sort().join("|") : row.id
      if (used.has(key)) continue
      used.add(key)
      list.push({row, pair})
    }
  }
  list.sort((a,b) => (b.pair?.score || 0) - (a.pair?.score || 0))
  historyList.replaceChildren(...list.map(({row,pair}) => {
    const item = element("div", "", "item")
    const title = row.listing.title + (pair ? " / " + pair.listing.title : "")
    const button = element("button", title)
    button.onclick = () => show(row,pair)
    item.append(button,element("small", pair ? labels[row.labels[pair.listing.id]] || "На проверку" : "Совпадений нет"))
    return item
  }))
  if (!list.length) historyList.textContent = "В очереди пока нет карточек по этому фильтру"
  return list
}

async function load() {
  try {
    const [overview, rows] = await Promise.all([api("/api/overview"),api("/api/queue")])
    results = rows
    const savedDistrict = district.value
    const districts = [...new Set(rows.map(r => r.listing.district).filter(Boolean))].sort()
    district.replaceChildren(new Option("Все районы",""), ...districts.map(value => new Option(value,value)))
    district.value = savedDistrict
    const last = overview.batches.find(row => row.status === "complete" && row.received) || overview.batches.find(row => row.status === "complete")
    const when = last ? new Date(last.finished_at).toLocaleString("ru-RU") : ""
    document.querySelector("#summary").textContent = last ?
      "Последний батч: " + when + " · обработано " + last.received + " · на проверку " + last.suspicious + " · ждут " + overview.waiting :
      "Пока нет завершённого батча · ждут " + overview.waiting
    const list = drawQueue()
    if (!selected && list.length) show(list[0].row,list[0].pair)
  } catch (error) {
    statusLine.textContent = error.message
  }
}

const listingForm = document.querySelector("#listing-form")
const entryStatus = document.querySelector("#entry-status")
listingForm.onsubmit = async event => {
  event.preventDefault()
  const form = new FormData(listingForm)
  const submit = listingForm.querySelector("button")
  const listing = {
    id: crypto.randomUUID(),
    title: form.get("title").trim(),
    city: form.get("city"),
    lat: Number(form.get("lat")),
    lon: Number(form.get("lon"))
  }
  for (const field of ["bedrooms", "price"]) {
    if (form.get(field) !== "") listing[field] = Number(form.get(field))
  }
  submit.disabled = true
  try {
    await api("/api/pending", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(listing)})
    listingForm.reset()
    entryStatus.textContent = "Объявление в очереди на следующий запуск"
    await load()
  } catch (error) {
    entryStatus.textContent = error.message
  } finally {
    submit.disabled = false
  }
}
document.querySelector("#refresh").onclick = load
district.onchange = filter.onchange = drawQueue
load()
