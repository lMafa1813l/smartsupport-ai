"""Rebuild the training corpus without reading any evaluation data."""

from pathlib import Path
from random import Random
from typing import get_args

from smartsupport.data import Category, Language, Priority, Ticket

OUTPUT = Path(__file__).resolve().parents[1] / "data/synthetic/tickets.jsonl"

# Scenario key, symptom, optional diagnostic detail and matching support action.
# Shared keys keep related ES/EN variants together without changing the JSONL schema.
CASES: dict[tuple[Category, Language], list[tuple[str, str, str, str]]] = {
    ("Account Access", "es"): [
        (
            "sms-mfa",
            "No llega el SMS del segundo factor",
            "El móvil termina en 28",
            "Revisar entregas del proveedor SMS y ofrecer un código de respaldo verificado",
        ),
        (
            "expired-invite",
            "La invitación al equipo ya caducó",
            "Dice invite_expired",
            "Invalidar la invitación vencida y enviar otra al correo del invitado",
        ),
        (
            "reset-link",
            "El enlace para cambiar la clave abre una página en blanco",
            "Veo reset inválido",
            "Solicitar otro enlace y abrir solo el más reciente en el navegador",
        ),
        (
            "sign-in",
            "No me deja iniciar sesión",
            "Sale 401 Unauthorized",
            "Verificar el identificador de la cuenta y renovar las credenciales",
        ),
        (
            "sign-out",
            "Se cierra la sesión sola",
            "Me devuelve al login cada minuto",
            "Comprobar la duración de sesión y las cookies del sitio",
        ),
        (
            "locked-account",
            "Mi perfil figura bloqueado",
            "Aparece LOCKED",
            "Verificar identidad y revisar el bloqueo en el registro de accesos",
        ),
        (
            "lost-rights",
            "Perdí permisos de edición",
            "El panel dice solo lectura",
            "Pedir al administrador que revise el rol asignado al grupo",
        ),
        (
            "google-login",
            "El acceso con Google falla",
            "Se queda en elegir cuenta",
            "Comprobar el correo vinculado y repetir el acceso con el perfil correcto",
        ),
    ],
    ("Account Access", "en"): [
        (
            "saml",
            "The SAML login keeps bouncing back",
            "The assertion says invalid audience",
            "Compare the IdP audience with the service provider entity ID",
        ),
        (
            "passkey",
            "My passkey is missing on this laptop",
            "WebAuthn shows no credentials",
            "Check the synced keychain and enroll this device via verified recovery",
        ),
        (
            "reset-link",
            "My reset token expired",
            "It lasted ten seconds",
            "Request a fresh reset link and check the server clock",
        ),
        (
            "sign-in",
            "I cannot sign in",
            "The page says invalid password",
            "Confirm the sign-in address and start password recovery",
        ),
        (
            "sign-out",
            "The site signs me out",
            "I lose my session on refresh",
            "Check site cookie permissions and session lifetime",
        ),
        (
            "locked-account",
            "My account is frozen",
            "Too many attempts apparently",
            "Verify ownership and review the failed login counter",
        ),
        (
            "lost-rights",
            "I lost admin rights",
            "The settings menu is gone",
            "Ask the workspace owner to review the assigned role",
        ),
        (
            "google-login",
            "Google sign-in stopped working",
            "It picks my personal address",
            "Select the linked work profile in the Google account chooser",
        ),
    ],
    ("Billing", "es"): [
        (
            "tax-id",
            "Falta el RUC en la factura",
            "El PDF deja vacío el campo fiscal",
            "Validar el RUC del perfil fiscal y solicitar la corrección del comprobante",
        ),
        (
            "coupon",
            "No aplicaron el cupón",
            "PROMO20 aparece aceptado",
            "Comprobar vigencia y plan elegible antes de ajustar el descuento",
        ),
        (
            "duplicate-charge",
            "Me cobraron dos veces",
            "Ambos cargos están liquidados",
            "Conciliar los identificadores de cobro y devolver el duplicado confirmado",
        ),
        (
            "card-declined",
            "La tarjeta sale rechazada",
            "El banco pide 3DS",
            "Reintentar la autenticación bancaria desde el portal de pagos",
        ),
        (
            "unused-seats",
            "Seguimos pagando por bajas",
            "Sobran tres licencias",
            "Comparar plazas contratadas con usuarios activos y ajustar la renovación",
        ),
        (
            "receipt",
            "No aparece el recibo",
            "Falta el de marzo",
            "Localizar el pago por fecha y reenviar el recibo al titular",
        ),
        (
            "refund",
            "El reembolso no llegó",
            "Han pasado quince días",
            "Consultar la referencia del abono y rastrearla con el banco",
        ),
        (
            "proration",
            "El total cambió al subir de plan",
            "Hay una línea de prorrateo",
            "Desglosar días facturados y crédito del plan anterior",
        ),
    ],
    ("Billing", "en"): [
        (
            "currency",
            "The invoice currency is wrong",
            "We agreed on GBP",
            "Check contract currency and request a corrected invoice",
        ),
        (
            "transfer",
            "Our bank transfer is still unmatched",
            "The wire memo has the order number",
            "Match the remittance reference and amount to the open invoice",
        ),
        (
            "duplicate-charge",
            "I got billed twice",
            "Two settled charges show up",
            "Compare transaction IDs and refund any confirmed duplicate",
        ),
        (
            "card-declined",
            "Card payment fails",
            "It says issuer declined",
            "Check the decline code and ask the issuer to authorize the payment",
        ),
        (
            "unused-seats",
            "We're paying for former staff",
            "Two seats are unused",
            "Review the seat count and reduce it for renewal",
        ),
        (
            "receipt",
            "I need a copy of my receipt",
            "It disappeared from billing history",
            "Find the transaction and resend the receipt to the billing contact",
        ),
        (
            "refund",
            "My refund is missing",
            "The credit still shows pending",
            "Trace the refund with the processor reference",
        ),
        (
            "proration",
            "The upgrade amount seems off",
            "I see a partial month",
            "Reconcile prorated fees against unused plan credit",
        ),
    ],
    ("Bug Report", "es"): [
        (
            "calendar-date",
            "El calendario guarda el día anterior",
            "Pasa con UTC-5",
            "Reproducir con esa zona y revisar la conversión de fecha a UTC",
        ),
        (
            "encoding",
            "Los acentos salen rotos al exportar",
            "La ñ queda como Ã±",
            "Abrir el CSV como UTF-8 y comprobar la codificación de salida",
        ),
        (
            "duplicate-save",
            "Guardar crea dos filas",
            "Hago un solo clic",
            "Inspeccionar las solicitudes de guardado y comprobar duplicados por ID",
        ),
        (
            "blank-editor",
            "La pantalla queda blanca al editar",
            "La consola marca TypeError",
            "Capturar la traza del editor y reproducir con las extensiones desactivadas",
        ),
        (
            "status-filter",
            "La búsqueda ignora el filtro",
            "Salen casos cerrados",
            "Comparar el filtro enviado con los estados devueltos",
        ),
        (
            "lost-draft",
            "Se pierde el borrador",
            "Desaparece al cambiar de pestaña",
            "Revisar el guardado automático y recuperar la última revisión",
        ),
        (
            "submit",
            "El botón de enviar no responde",
            "Queda gris incluso con datos",
            "Inspeccionar las validaciones del formulario y los campos obligatorios",
        ),
        (
            "attachment-crash",
            "La app se cae al adjuntar",
            "Es un PNG de 2 MB",
            "Reproducir con un PNG de prueba y recoger el registro de cierre",
        ),
    ],
    ("Bug Report", "en"): [
        (
            "print",
            "Printing cuts off the last column",
            "It happens on A4",
            "Preview in landscape and check the print stylesheet width",
        ),
        (
            "card-owner",
            "Dragging a card changes its owner",
            "It inherits the target lane admin",
            "Compare assignment events before and after a board move",
        ),
        (
            "duplicate-save",
            "Saving creates duplicate entries",
            "I only click once",
            "Trace save requests and check record IDs before merging duplicates",
        ),
        (
            "blank-editor",
            "The editor opens blank",
            "Console shows a null reference",
            "Collect the stack trace and retry in a clean browser profile",
        ),
        (
            "status-filter",
            "Filtering by status gives wrong results",
            "Archived items slip through",
            "Compare submitted status parameters against returned records",
        ),
        (
            "lost-draft",
            "My draft vanishes",
            "Switching tabs wipes it",
            "Inspect autosave events and restore the latest revision",
        ),
        (
            "submit",
            "Submit stays disabled",
            "Every field is valid",
            "Inspect form validation errors and required fields",
        ),
        (
            "attachment-crash",
            "Uploading a file crashes the app",
            "Even a tiny JPEG triggers it",
            "Collect crash logs and reproduce with a sample image",
        ),
    ],
    ("Performance", "es"): [
        (
            "stale-index",
            "El índice de búsqueda tarda en actualizarse",
            "Los resultados llevan media hora de atraso",
            "Medir el retraso del indexador y revisar la cola de documentos",
        ),
        (
            "ram",
            "La app consume toda la RAM",
            "Sube a 6 GB sin usarla",
            "Tomar perfiles de memoria en reposo y comparar objetos retenidos",
        ),
        (
            "dashboard",
            "El tablero tarda en abrir",
            "La carga supera los 20 segundos",
            "Medir la latencia por widget y aislar la consulta más lenta",
        ),
        (
            "export",
            "La exportación se atasca",
            "Error 504 tras dos minutos",
            "Revisar tiempos del proceso y dividir la exportación en lotes",
        ),
        (
            "search",
            "Buscar va lentísimo",
            "El p95 llega a 9 s",
            "Revisar el plan de consulta y los índices de búsqueda",
        ),
        (
            "typing",
            "Hay mucho retraso al escribir",
            "Cada tecla tarda un segundo",
            "Perfilar el hilo principal al teclear y aislar tareas largas",
        ),
        (
            "report-timeout",
            "El informe agota el tiempo de espera",
            "Recibo timeout con 500 filas",
            "Medir la consulta del informe y reducir el rango temporal",
        ),
        (
            "upload",
            "Subir archivos va a tirones",
            "No pasa de 20 KB/s",
            "Comparar la velocidad de subida por red y medir latencia del almacenamiento",
        ),
    ],
    ("Performance", "en"): [
        (
            "scrolling",
            "Scrolling stutters badly",
            "The list drops to 5 fps",
            "Profile rendering and check how many rows are mounted",
        ),
        (
            "worker-backlog",
            "Background workers are falling behind",
            "Queue age is 45 minutes",
            "Compare worker throughput with arrivals and drain stalled jobs",
        ),
        (
            "dashboard",
            "The dashboard loads slowly",
            "First paint takes 18 seconds",
            "Time each widget request and isolate the slow query",
        ),
        (
            "export",
            "My export hangs",
            "Gateway returns Error 504",
            "Inspect job duration and retry in smaller batches",
        ),
        (
            "search",
            "Search takes forever",
            "Even exact matches need 12 seconds",
            "Check query plans and index usage for exact matches",
        ),
        (
            "typing",
            "Typing feels delayed",
            "Letters show up in bursts",
            "Record a browser performance trace while typing",
        ),
        (
            "report-timeout",
            "Reports keep timing out",
            "I get a timeout at 60 seconds",
            "Measure report execution time and narrow the date range",
        ),
        (
            "upload",
            "Uploads crawl",
            "Speed drops below 10 KB/s",
            "Compare network throughput with storage write latency",
        ),
    ],
    ("Integration/API", "es"): [
        (
            "webhook-signature",
            "La firma del webhook no coincide",
            "El HMAC cambia al parsear JSON",
            "Validar el HMAC sobre los bytes originales antes de deserializar",
        ),
        (
            "soap",
            "El cliente SOAP rechaza el contrato",
            "No resuelve el WSDL",
            "Comprobar la URL del WSDL y regenerar el cliente con el contrato vigente",
        ),
        (
            "customers-token",
            "El endpoint de clientes rechaza el token",
            "GET /customers devuelve 401 Unauthorized",
            "Verificar caducidad y alcance del token para lectura de clientes",
        ),
        (
            "crm-page",
            "El conector de CRM deja contactos fuera",
            "Faltan los de la segunda página",
            "Seguir el cursor de paginación hasta agotar resultados",
        ),
        (
            "rate-limit",
            "La API corta las peticiones",
            "Recibo HTTP 429",
            "Respetar Retry-After y limitar la concurrencia del cliente",
        ),
        (
            "slack-scope",
            "El bot de Slack no publica",
            "Devuelve missing_scope",
            "Revisar el permiso de escritura y volver a autorizar el bot",
        ),
        (
            "order-amount",
            "El POST de pedidos falla",
            "Responde 422 al enviar el importe",
            "Validar tipo y formato del importe contra el esquema del endpoint",
        ),
        (
            "erp-sync",
            "No se sincroniza el ERP",
            "El conector dice timeout",
            "Revisar trazas del conector y reintentar el lote con deduplicación",
        ),
    ],
    ("Integration/API", "en"): [
        (
            "graphql",
            "GraphQL rejects my query",
            "Unknown field on Ticket",
            "Compare selected fields with the current GraphQL schema",
        ),
        (
            "oauth",
            "OAuth callback fails",
            "I get redirect_uri_mismatch",
            "Match the registered callback URL exactly including the trailing slash",
        ),
        (
            "customers-token",
            "The customers endpoint refuses my token",
            "GET returns 401 Unauthorized",
            "Check token expiry and customer read scope",
        ),
        (
            "crm-page",
            "The CRM connector skips contacts",
            "Only page one arrives",
            "Follow the next cursor until all pages are consumed",
        ),
        (
            "rate-limit",
            "Our API client hits rate limits",
            "Status 429 on bursts",
            "Honor Retry-After and cap concurrent requests",
        ),
        (
            "slack-scope",
            "The Slack bot cannot post",
            "It reports missing_scope",
            "Check chat write scope and reauthorize the bot",
        ),
        (
            "order-amount",
            "Order creation via REST fails",
            "POST returns 422 for amount",
            "Validate the amount against the request schema",
        ),
        (
            "erp-sync",
            "ERP sync stopped",
            "The connector reports a timeout",
            "Trace connector latency and retry with an idempotency key",
        ),
    ],
    ("Feature Request", "es"): [
        (
            "redaction",
            "Necesitamos ocultar datos personales en capturas",
            "Buscamos difuminado automático",
            "Registrar los campos sensibles y proponer una herramienta de redacción local",
        ),
        (
            "read-aloud",
            "¿Pueden añadir lectura en voz alta?",
            "Nos serviría un botón de narración",
            "Recoger requisitos de accesibilidad y probar un lector de pantalla",
        ),
        (
            "excel",
            "Hace falta exportar a Excel",
            "Queremos un XLSX nativo",
            "Documentar las columnas deseadas y ofrecer importar el CSV en Excel",
        ),
        (
            "scheduled-reports",
            "Quisiera programar informes",
            "Necesito envío semanal",
            "Registrar frecuencia y destinatarios y compartir la exportación manual",
        ),
        (
            "dark-theme",
            "Nos falta un tema oscuro",
            "Preferimos fondo negro",
            "Recoger requisitos de contraste y probar el tema del sistema",
        ),
        (
            "bulk-edit",
            "Sería útil editar en lote",
            "Queremos cambiar cien estados juntos",
            "Documentar los campos masivos y revisar opciones de importación",
        ),
        (
            "saved-filters",
            "¿Podrían sumar filtros guardados?",
            "Reutilizamos siempre la misma vista",
            "Registrar criterios persistentes y probar un marcador con la URL filtrada",
        ),
        (
            "email-alerts",
            "Pedimos alertas por correo",
            "Interesan los cambios de estado",
            "Recoger eventos y destinatarios y revisar suscripciones disponibles",
        ),
    ],
    ("Feature Request", "en"): [
        (
            "offline",
            "Could you add offline mode?",
            "We need local drafts without Wi-Fi",
            "Capture sync requirements and suggest encrypted local drafts in an approved editor",
        ),
        (
            "dual-approval",
            "We need a two-person approval option",
            "A second reviewer should sign off",
            "Document approval roles and propose a manual review checklist",
        ),
        (
            "excel",
            "Please support Excel output",
            "Native XLSX would help",
            "Collect required columns and explain CSV import in Excel",
        ),
        (
            "scheduled-reports",
            "Can we schedule reports?",
            "A Monday digest would work",
            "Record cadence and recipients and share manual export steps",
        ),
        (
            "dark-theme",
            "I'd love a dark theme",
            "We prefer charcoal backgrounds",
            "Capture contrast requirements and check system theme options",
        ),
        (
            "bulk-edit",
            "Please add bulk editing",
            "We want to update many owners at once",
            "List fields to update and review import options",
        ),
        (
            "saved-filters",
            "Could we save filters?",
            "We reuse the same search daily",
            "Record filter criteria and test bookmarking the filtered URL",
        ),
        (
            "email-alerts",
            "We'd like email alerts",
            "Notify us on status changes",
            "Collect event preferences and review existing subscriptions",
        ),
    ],
}

CONTEXT = {
    "es": [
        "Hola",
        "Consulta desde Lima",
        "En la oficina",
        "Soy del equipo de ventas",
        "Buenas",
        "Desde ayer",
        "Aviso del equipo técnico",
        "En nuestra cuenta de empresa",
        "Una duda de soporte",
        "Paso el reporte del turno de noche",
    ],
    "en": [
        "Hi there",
        "On our team account",
        "Reporting from the London branch",
        "Quick question",
        "Since yesterday",
        "Support team",
        "From the technical team",
        "At the office",
        "Following up from sales",
        "Just heard from our night shift",
    ],
}
IMPACT: dict[Language, dict[Priority, list[str]]] = {
    "es": {
        "Low": [
            "Sin prisa, es una prueba personal",
            "Solo por comodidad",
            "Puede esperar al mes que viene",
            "Es un detalle menor",
            "No afecta el trabajo",
            "Lo revisamos cuando haya tiempo",
            "Nada urgente",
            "Solo me interesa para una demo futura",
        ],
        "Medium": [
            "Puedo seguir con el método manual",
            "Nos las arreglamos hasta el viernes",
            "Me retrasa pero puedo continuar",
            "Hay otra vía, aunque lleva más pasos",
            "Afecta mi rutina diaria, sin bloqueos",
            "Tengo un apaño para esta semana",
            "Lo necesitamos en unos días",
            "Por ahora lo cubre un compañero",
        ],
        "High": [
            "El equipo de ventas queda bloqueado hoy",
            "Tengo una entrega en una hora y no puedo avanzar",
            "Urge para el cierre de hoy",
            "Tres agentes parados desde esta mañana",
            "Peligra el plazo de esta tarde",
            "Una sucursal no puede operar",
            "Necesitamos resolverlo antes del turno de hoy",
            "Bloquea la entrega de un cliente importante",
        ],
        "Critical": [
            "Toda la operación en producción está parada",
            "Nadie puede atender pedidos, sin alternativa",
            "Estamos perdiendo todas las ventas ahora mismo",
            "Servicio detenido para todos los clientes",
            "Paro total, necesitamos ayuda inmediata",
            "Toda la empresa está sin operar y no hay plan B",
            "Bloqueo general en vivo, perdemos dinero cada minuto",
            "Emergencia, el servicio entero está suspendido",
        ],
    },
    "en": {
        "Low": [
            "No rush, just testing",
            "Only a convenience thing",
            "Next month is fine",
            "Minor annoyance",
            "No impact on work",
            "Whenever you have time",
            "Just curious",
            "Only for a future demo",
        ],
        "Medium": [
            "I can still work manually",
            "We can manage until Friday",
            "It slows me down but I can continue",
            "There's a longer workaround",
            "Daily nuisance, nothing blocked",
            "We have a temporary fix for this week",
            "Needed in a few days",
            "A colleague can cover for now",
        ],
        "High": [
            "Sales is blocked today",
            "My delivery is due in an hour and I'm stuck",
            "Urgent for today's close",
            "Three agents can't work this morning",
            "This afternoon's deadline is at risk",
            "One branch cannot operate",
            "We need help before today's shift",
            "A major client handover is blocked",
        ],
        "Critical": [
            "All production work has stopped",
            "Nobody can process orders and there's no fallback",
            "We're losing every sale right now",
            "Service suspended for every customer",
            "Complete outage, immediate help needed",
            "The whole company is down with no backup",
            "Global live incident, losing money every minute",
            "Emergency, all operations halted",
        ],
    },
}


def compose(rng: Random, lang: Language, symptom: str, detail: str, impact: str) -> str:
    """Mix sentence order, length, punctuation and occasional typos."""
    context = rng.choice(CONTEXT[lang])
    end = "" if symptom.endswith("?") else "."
    text = rng.choice(
        [
            f"{context}. {symptom}{end} {detail}. {impact}.",
            f"{impact} — {symptom}{end}",
            f"{symptom}{end} {impact} ({detail}).",
            f"{context}: {symptom}{end} {impact}.",
            f"{impact}. {detail}. {symptom}{end}",
            f"{symptom} / {detail} / {impact}",
            f"{symptom}{end} {impact}.",
        ]
    )
    if rng.random() < 0.1:
        words = [
            word for word in text.split() if word.isalpha() and word.islower() and len(word) > 5
        ]
        if words:
            word = rng.choice(words)
            text = text.replace(word, word[:2] + word[3:], 1)
    return text


def generate(seed: int = 42) -> list[Ticket]:
    """Cross each case with all impacts and rotate two extra examples per group."""
    rng = Random(seed)
    priorities: tuple[Priority, ...] = get_args(Priority)
    records = []
    for group, ((category, lang), cases) in enumerate(CASES.items()):
        for index, (_, symptom, detail, resolution) in enumerate(cases):
            labels = list(priorities)
            if index >= 6:
                labels.append(priorities[(group // 2 + 2 * (group % 2) + index) % 4])
            for priority in labels:
                impact = rng.choice(IMPACT[lang][priority])
                records.append(
                    Ticket(
                        id=f"S{len(records) + 1:03}",
                        text=compose(rng, lang, symptom, detail, impact),
                        lang=lang,
                        category=category,
                        priority=priority,
                        resolution=resolution,
                    )
                )
    rng.shuffle(records)
    return records


def main(output: Path = OUTPUT, seed: int = 42) -> None:
    """Write UTF-8 JSON lines with stable LF endings."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as target:
        for ticket in generate(seed):
            target.write(ticket.model_dump_json() + "\n")


if __name__ == "__main__":
    main()
