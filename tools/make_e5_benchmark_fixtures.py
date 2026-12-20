"""Create deterministic multilingual E5 passage fixtures using the official tokenizer JSON.

Medium and long documents cycle natural sentences to control length. This is a
compute workload, not a representative distribution of natural documents.
"""

from pathlib import Path
import argparse
import hashlib

from tokenizers import Tokenizer


SAMPLES = [
    ("English", [
        "Researchers compare several methods for learning useful patterns from small collections of text.",
        "They record the inputs, examine the outputs, and repeat the experiment under the same conditions.",
        "A careful report explains where the data came from and what the measurements can support.",
    ]),
    ("English", [
        "The city library opened a quiet reading room beside the old courtyard.",
        "Visitors can borrow books, study local history, and ask staff for help finding reliable sources.",
        "In the afternoon, sunlight moves across the windows while people read at the tables.",
    ]),
    ("German", [
        "Forschende vergleichen mehrere Methoden, um Muster in kleinen Textsammlungen zu erkennen.",
        "Sie dokumentieren die Eingaben, prüfen die Ergebnisse und wiederholen den Versuch unter gleichen Bedingungen.",
        "Ein sorgfältiger Bericht erklärt die Herkunft der Daten und die Grenzen der Messung.",
    ]),
    ("German", [
        "Die Stadtbibliothek eröffnete einen ruhigen Lesesaal neben dem alten Innenhof.",
        "Besucher können Bücher ausleihen, die Geschichte der Region erkunden und das Personal um Hilfe bitten.",
        "Am Nachmittag fällt das Sonnenlicht durch die Fenster auf die Tische.",
    ]),
    ("Spanish", [
        "Los investigadores comparan varios métodos para descubrir patrones en pequeñas colecciones de textos.",
        "Registran las entradas, revisan los resultados y repiten el experimento bajo las mismas condiciones.",
        "Un informe cuidadoso explica el origen de los datos y los límites de cada medición.",
    ]),
    ("Spanish", [
        "La biblioteca de la ciudad abrió una sala de lectura tranquila junto al patio antiguo.",
        "Los visitantes pueden pedir libros prestados, estudiar la historia local y consultar fuentes fiables.",
        "Por la tarde, la luz del sol cruza las ventanas mientras la gente lee.",
    ]),
    ("Greek", [
        "Οι ερευνητές συγκρίνουν μεθόδους για να αναγνωρίσουν μοτίβα σε μικρές συλλογές κειμένων.",
        "Καταγράφουν τις εισόδους, εξετάζουν τα αποτελέσματα και επαναλαμβάνουν το πείραμα με τις ίδιες συνθήκες.",
        "Μια προσεκτική αναφορά εξηγεί την προέλευση των δεδομένων και τα όρια των μετρήσεων.",
    ]),
    ("Greek", [
        "Η δημοτική βιβλιοθήκη άνοιξε μια ήσυχη αίθουσα ανάγνωσης δίπλα στην παλιά αυλή.",
        "Οι επισκέπτες μπορούν να δανειστούν βιβλία και να μελετήσουν την τοπική ιστορία.",
        "Το απόγευμα το φως περνά από τα παράθυρα και φωτίζει τα τραπέζια.",
    ]),
    ("Japanese", [
        "研究者たちは少量の文章から有用な傾向を見つけるため、複数の方法を比較します。",
        "入力と結果を記録し、同じ条件で実験を繰り返して違いを確かめます。",
        "丁寧な報告書にはデータの出所と測定から分かる範囲を明記します。",
    ]),
    ("Japanese", [
        "市立図書館は古い中庭の隣に静かな閲覧室を開設しました。",
        "利用者は本を借りたり、地域の歴史を調べたり、職員に資料の探し方を相談したりできます。",
        "午後には窓から日光が差し込み、机の上をゆっくりと照らします。",
    ]),
    ("Hebrew", [
        "חוקרים משווים כמה שיטות כדי לזהות דפוסים שימושיים באוספים קטנים של טקסטים.",
        "הם מתעדים את הקלטים, בודקים את התוצאות וחוזרים על הניסוי באותם תנאים.",
        "דוח זהיר מסביר מה מקור הנתונים ומה ניתן להסיק מן המדידות.",
    ]),
    ("Hebrew", [
        "הספרייה העירונית פתחה חדר קריאה שקט ליד החצר הישנה.",
        "מבקרים יכולים לשאול ספרים, ללמוד על ההיסטוריה המקומית ולבקש עזרה במציאת מקורות אמינים.",
        "בשעות אחר הצהריים אור השמש עובר דרך החלונות ומאיר את השולחנות.",
    ]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/fixtures"))
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    targets = {"short": (15, 64), "medium": (100, 256), "long": (380, 500)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group, (minimum, maximum) in targets.items():
        docs = []
        lengths = []
        for language, sentences in SAMPLES:
            chosen = []
            for index in range(120):
                chosen.append(sentences[index % len(sentences)])
                text = " ".join(chosen)
                length = len(tokenizer.encode("passage: " + text).ids)
                if length >= minimum:
                    break
            if not minimum <= length <= maximum:
                raise ValueError(f"{group} {language} length {length} outside range")
            docs.append(text)
            lengths.append(length)
        path = args.output_dir / f"e5_{group}.txt"
        payload = ("\n".join(docs) + "\n").encode("utf-8")
        path.write_bytes(payload)
        print(group, path, "sha256", hashlib.sha256(payload).hexdigest(),
              "lengths", lengths)


if __name__ == "__main__":
    main()
