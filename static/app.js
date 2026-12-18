/* Client-side interactivity for AI Smart Study Assistant */

function toggleSidebar(open) {
    const sidebar = document.getElementById("appSidebar");
    const overlay = document.getElementById("sidebarOverlay");
    if (!sidebar || !overlay) return;
    sidebar.classList.toggle("open", open);
    overlay.classList.toggle("open", open);
}

function togglePasswordField(inputId, btn) {
    const input = document.getElementById(inputId);
    if (!input) return;
    const isPassword = input.type === "password";
    input.type = isPassword ? "text" : "password";
    if (btn) btn.textContent = isPassword ? "🙈" : "👁";
}

function copyTextById(elementId, button) {
    const target = document.getElementById(elementId);
    if (!target) return;
    const text = target.innerText || target.textContent || "";
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
        if (button) {
            const orig = button.textContent;
            button.textContent = "✓ Copied";
            setTimeout(() => { button.textContent = orig; }, 1800);
        }
    });
}

function filterSubjects(query) {
    const q = (query || "").trim().toLowerCase();
    document.querySelectorAll("#subjectsGrid [data-subject-text]").forEach((card) => {
        const text = card.getAttribute("data-subject-text") || "";
        card.style.display = text.includes(q) ? "" : "none";
    });
}

async function togglePlannerSession(sessionId, button) {
    const csrfMeta = document.querySelector('meta[name="csrf-token"]');
    const token = csrfMeta ? csrfMeta.getAttribute("content") : "";
    try {
        const resp = await fetch(`/planner/session/${sessionId}/toggle`, {
            method: "POST",
            headers: {
                "X-CSRFToken": token,
                "X-Requested-With": "XMLHttpRequest",
            },
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) return;
        const row = document.querySelector(`[data-session-row="${sessionId}"]`);
        if (row) row.classList.toggle("is-done", data.is_completed);
        if (button) {
            button.classList.toggle("btn-success", data.is_completed);
            button.classList.toggle("btn-secondary", !data.is_completed);
            button.textContent = data.is_completed ? "✓ Done" : "Mark Done";
        }
    } catch (_err) {
        // Ignore transient network errors
    }
}

document.addEventListener("DOMContentLoaded", () => {
    // Highlight dropzone when dragging files
    document.querySelectorAll(".dropzone").forEach((zone) => {
        zone.addEventListener("dragover", (e) => {
            e.preventDefault();
            zone.classList.add("dragover");
        });
        zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
        zone.addEventListener("drop", () => zone.classList.remove("dragover"));
    });
});
