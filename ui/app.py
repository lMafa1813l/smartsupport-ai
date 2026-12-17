"""Run from the project root with python -m streamlit run ui/app.py."""

import httpx
import streamlit as st

from ui.client import ApiError, Record, TicketClient

EXAMPLES = {
    "Español": ("No puedo iniciar sesión desde que cambié de teléfono.", "es"),
    "Inglés": ("Our production API returns 504 on every request.", "en"),
    "Entre idiomas": ("Al entrar por Okta vuelvo al inicio. ¿Falla la audiencia SAML?", "es"),
    "Fuera de dominio": ("¿Qué ingredientes lleva una paella?", "es"),
}
PAGE_SIZE = 10


def clear_analysis() -> None:
    st.session_state.pop("analysis", None)
    st.session_state.pop("saved_id", None)


def load_example(text: str, lang: str) -> None:
    clear_analysis()
    st.session_state.ticket_text = text
    st.session_state.lang = lang


def show_analysis(result: Record) -> None:
    if result["needs_human_review"]:
        st.error("**Se requiere revisión humana** · Verifica la clasificación antes de actuar.")
    else:
        st.success("✓ Sin revisión humana requerida por el modelo")
    category, priority, confidence = st.columns(3)
    category.metric("Categoría", result["category"])
    priority.metric("Prioridad sugerida", result["suggested_priority"])
    confidence.metric("Confianza de categoría", f"{result['confidence']:.1%}")
    st.subheader("Acción sugerida")
    st.text(result["suggested_action"])
    st.subheader("Tickets similares")
    if result["similar_tickets"]:
        st.dataframe(result["similar_tickets"], hide_index=True)
    else:
        st.info("No hay tickets similares.")


def triage(api: TicketClient) -> None:
    state = st.session_state
    st.caption("Carga un ejemplo o escribe el problema que quieres analizar.")
    for column, (label, example) in zip(st.columns(4), EXAMPLES.items(), strict=True):
        column.button(label, on_click=load_example, args=example, use_container_width=True)
    text = st.text_area("Descripción del problema", key="ticket_text", on_change=clear_analysis)
    lang = st.selectbox("Idioma del ticket", ["es", "en"], key="lang", on_change=clear_analysis)
    if st.button("Analizar", type="primary", disabled=not text.strip()):
        clear_analysis()
        state.analysis = api.analyze(text)
    if "analysis" in state:
        if "saved_id" not in state and st.button("Guardar como ticket abierto"):
            created = api.create(text, lang)
            state.saved_id = created["ticket"]["id"]
            state.analysis = created["analysis"]
            state.pop("page_rows", None)
        if "saved_id" in state:
            st.success(f"Ticket registrado · {state.saved_id}")
        show_analysis(state.analysis)


def compare(api: TicketClient) -> None:
    st.caption("Consulta docs/METRICS.md para comparar el rendimiento medido de los tres modos.")
    with st.form("search"):
        query = st.text_input("Consulta")
        k = st.slider("Resultados por modo", 1, 10, 5)
        submitted = st.form_submit_button("Comparar")
    if submitted and query.strip():
        results = api.compare(query, k)
        for column, mode in zip(st.columns(3), ("keyword", "semantic", "hybrid"), strict=True):
            column.subheader(mode)
            if results[mode]:
                rows = [
                    {"Puesto": hit["rank"], "ID": hit["ticket_id"], "Puntos": hit["score"]}
                    for hit in results[mode]
                ]
                column.dataframe(rows, hide_index=True)
            else:
                column.info("Sin resultados.")


def registered(api: TicketClient) -> None:
    state = st.session_state
    page = state.get("page", 1)
    previous, refresh, following = st.columns(3)
    rows = state.get("page_rows", [])
    if previous.button("Anterior", disabled=page == 1):
        page -= 1
    if following.button("Siguiente", disabled=len(rows) <= PAGE_SIZE):
        page += 1
    if refresh.button("Cargar / actualizar") or page != state.get("page", 1):
        rows = api.list_tickets(PAGE_SIZE + 1, (page - 1) * PAGE_SIZE)
        state.page_rows = rows
        state.page = page
        st.rerun()
    if not rows:
        st.info("No hay tickets." if "page_rows" in state else "Pulsa Cargar para ver los tickets.")
        return
    st.caption(f"Página {page}")
    visible = rows[:PAGE_SIZE]
    st.dataframe(visible, hide_index=True, column_order=["id", "category", "priority", "text"])
    selected = st.selectbox("Detalle del ticket", [row["id"] for row in visible], index=None)
    if selected:
        st.json(api.detail(selected))


def main() -> None:
    st.set_page_config(page_title="SmartSupport AI", layout="wide")
    st.title("SmartSupport AI")
    st.sidebar.info(
        "Datos sintéticos y curados con fines de demostración. Los umbrales son experimentales. "
        "Consulta docs/METRICS.md para ver las métricas vigentes."
    )
    with httpx.Client(timeout=60.0) as http:
        api = TicketClient(http)
        if st.sidebar.button("Comprobar API"):
            try:
                st.sidebar.success(f"API · {api.health()['status']}")
            except ApiError as exc:
                st.sidebar.error(str(exc))
        tabs = st.tabs(["Triaje de ticket", "Comparador de búsqueda", "Tickets registrados"])
        for tab, render in zip(tabs, (triage, compare, registered), strict=True):
            with tab:
                try:
                    render(api)
                except ApiError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
