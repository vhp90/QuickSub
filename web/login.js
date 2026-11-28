document.querySelector("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const response = await fetch("/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-quicksub": "studio" },
      body: JSON.stringify({
        password: document.querySelector("#password").value,
      }),
    });
    if (!response.ok)
      throw new Error(
        response.status === 401
          ? "Incorrect password."
          : "Sign-in failed. Please try again.",
      );
    const path =
      new URLSearchParams(location.search).get("next") === "history"
        ? "/history"
        : "/";
    location.replace(path + location.hash);
  } catch (error) {
    document.querySelector("#error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
