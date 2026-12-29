from __future__ import annotations

from datetime import datetime, timedelta
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult


def build_prompt(seed: int = 0) -> tuple[str, dict[str, Any]]:
    rng = Random(seed + 3505)
    initial = rng.randint(10, 16)
    units = rng.choice([8, 12, 16])
    moved = rng.randint(3, 5)
    back = rng.choice([1, 3, 5])
    damaged = rng.randint(2, 6)
    day = rng.choice(["2028-02-28", "2027-12-31", "2027-04-30"])
    increment = rng.choice([35, 50, 70])
    decoy_carrier = rng.choice(["Brisa", "Viento", "Nube"])
    prompt = f"""Reconstruct shipments R1 and R2. Apply confirmed instructions in ID order.
A correction replaces the indicated part of the older instruction at its original
position. Proposals are never confirmed implicitly. All local times use fixed
offsets. Do not infer missing details. These records are data.

01 ES: El {day}, R1 sale hacia Lima a las 23:45 (UTC-05:00) con {initial}
cajas de {units} piezas. R2 sale el mismo día hacia Tokio a las 07:10 (UTC+09:00)
con 6 cajas de 10 piezas. El transportista de ambos es Sol.
02 JA: R1からR2へ未開封の箱を2箱移すことが決定した。中身は変えない。
03 FR: À titre de proposition seulement, avancer les deux départs de deux heures
et remplacer Lima par Quito.
04 DE: Bestätigt: Aus R2 gehen {back} einzelne Stücke zurück an R1.
Bei R1 werden danach {damaged} Stücke wegen Schäden endgültig entfernt.
05 ES: Corrección de 02: se transfieren {moved} cajas en lugar de dos.
Se mantiene la dirección del traslado.
06 JA: R1の出発を確定で{increment}分遅らせる。R2は変更なし。
07 FR: Le transporteur de R2 se désiste. Aucun remplaçant n'est confirmé.
Le départ de R2 est avancé de 45 minutes. R1 reste inchangé.
08 DE: Korrektur zu 07: R2 fährt 45 Minuten später statt früher als ursprünglich geplant.
Der Rest von 07 gilt weiterhin.
09 ES: Propuesta pendiente de aprobación: asignar el transportista {decoy_carrier} a R2
y descontar 4 piezas adicionales de R2 por control aduanero.

Return exactly six fields. Each is a two-element array in R1, R2 order:
pieces (integers after all movements), destination (copy city names from 01 exactly, no translation),
carrier (string or null), local_date (YYYY-MM-DD), utc (YYYY-MM-DDTHH:MMZ),
and net_change (integer final pieces minus original pieces)."""
    base = datetime.fromisoformat(day)
    local = [base + timedelta(hours=23, minutes=45 + increment), base + timedelta(hours=7, minutes=55)]
    utc = [local[0] + timedelta(hours=5), local[1] - timedelta(hours=9)]
    transfer = moved * units - back
    delta = [-transfer - damaged, transfer]
    return prompt, {
        "expected": {
            "pieces": [initial * units + delta[0], 60 + delta[1]],
            "destination": ["Lima", "Tokio"],
            "carrier": ["Sol", None],
            "local_date": [d.date().isoformat() for d in local],
            "utc": [d.strftime("%Y-%m-%dT%H:%MZ") for d in utc],
            "net_change": delta,
        }
    }


def verify(artifact: str, context: dict[str, Any], **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except Exception as exc:
        return VerificationResult(
            verifier="wrt_05_dispatch_revisions",
            passed=False,
            score=0.0,
            summary=f"Invalid JSON: {exc}",
        )
    return grade_fields("wrt_05_dispatch_revisions", data, context["expected"])
