const form = document.getElementById("predict-form");
const resultCard = document.getElementById("result-card");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const payload = {
    category: form.category.value,
    price: form.price.value,
    discount: form.discount.value,
    rating: form.rating.value,
    delivery_time: form.delivery_time.value,
    review_text: form.review_text.value,
  };

  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const data = await response.json();

  // Update result fields
  document.getElementById("return_prediction").textContent = data.return_prediction;
  document.getElementById("return_probability").textContent = (data.return_probability * 100).toFixed(1) + "%";
  document.getElementById("risk_score").textContent = data.risk_score;
  
  // Apply sentiment styling
  const sentimentElement = document.getElementById("sentiment_result");
  sentimentElement.textContent = data.sentiment_result;
  sentimentElement.className = data.sentiment_result === "Positive" ? "sentiment-positive" : "sentiment-negative";

  // Update fake review info
  document.getElementById("fake_review_label").textContent = data.fake_review_label;
  document.getElementById("fake_review_score").textContent = data.fake_review_label;
  document.getElementById("fake_score_pct").textContent = data.fake_review_score;

  // Update suggestions
  const suggestionsList = document.getElementById("suggestions");
  suggestionsList.innerHTML = "";
  data.suggestions.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    suggestionsList.appendChild(li);
  });

  resultCard.classList.remove("hidden");
  
  // Smooth scroll to results
  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
});
