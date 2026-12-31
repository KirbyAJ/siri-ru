"""The front-end: how text becomes the phonemes of the voice.  No model is run, so this
is fast; `--frames` prints the same phonemes.  The assertions are the Rust engine's
(`tests/text.rs`), and the phonemes are held against the Rust front-end's own output
(`examples/phonemes`) when it is built."""

import random
import subprocess
import unittest
from pathlib import Path

from siri_ru import assets, g2p_ru, hard_e, e_to_yo, stress_dict
from siri_ru.voice import ESPRESSO_WRNN_NET, load_phone_map, pause_after, PAUSE_AFTER_CLAUSE, PAUSE_AFTER_SENTENCE

REPO = Path(__file__).resolve().parents[2]
RUST_PHONEMES = REPO / "target" / "release" / "examples" / "phonemes"


def phone_map():
    return load_phone_map(assets.voice_dir())


def chunks(text):
    return [" ".join(c) for c in g2p_ru.text_to_chunks(text, phone_map())]


def words(chunk):
    """The words of one chunk: the phonemes between the `#`, punctuation left out."""
    out, word = [], []
    for p in chunk.split(" "):
        if p == "#":
            if word:
                out.append(" ".join(word))
            word = []
        elif p in (",", ".", ":", ";", "!", "?", "~"):
            pass
        else:
            word.append(p)
    if word:
        out.append(" ".join(word))
    return out


def said(text):
    """The words of a short text, as a string a test can compare with."""
    return " | ".join(w for c in chunks(text) for w in words(c))


def rust_phonemes(text):
    """The Rust front-end's chunks of a text, or None when its example is not built."""
    if not RUST_PHONEMES.is_file():
        return None
    r = subprocess.run([str(RUST_PHONEMES), text], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    return [l for l in r.stdout.decode("utf-8").split("\n") if l.strip()]


class FrontEnd(unittest.TestCase):
    def test_a_line_break_is_a_word_boundary(self):
        self.assertEqual(len(chunks("И днём и ночью кот учёный\nВсё ходит по цепи кругом.")), 1)
        self.assertEqual(chunks("И днём и ночью кот учёный\nВсё ходит по цепи кругом."),
                         chunks("И днём и ночью кот учёный Всё ходит по цепи кругом."))

    def test_a_sentence_ends_at_a_full_stop_a_question_or_an_exclamation_mark_only(self):
        self.assertEqual(len(chunks("Первое предложение. Второе")), 2)
        self.assertEqual(len(chunks("Вопрос? Да! Нет.")), 3)
        self.assertEqual(len(chunks("Там чудеса: там леший бродит, русалка сидит; всё так.")), 1)
        self.assertTrue(chunks("Первое предложение. Второе")[0].endswith("# . ~"))
        self.assertTrue(chunks("Вопрос? Да")[0].endswith("# ? ~"))

    def test_an_ellipsis_is_one_clause_mark(self):
        self.assertEqual(len(chunks("Там русский дух... там Русью пахнет!")), 1)
        self.assertIn("x # , # t a m", chunks("Там русский дух... там")[0], "the `...` is a comma")

    def test_a_sentence_too_long_for_the_model_is_cut_at_its_last_clause_mark(self):
        text = (assets.dir() / "texts" / "russian.txt").read_text(encoding="utf-8")
        c = chunks(text)
        self.assertEqual(len(c), 5, "three sentences, the long middle one cut in three")
        for chunk in c:
            self.assertLess(len(chunk.split(" ")), 251, "a chunk has to stay inside the model's 251 phonemes")
        self.assertTrue(c[0].endswith("# . ~"), c[0])
        # the cuts fall on clause marks (после «полны;» и «леса,"), so the pieces end like clauses do
        self.assertTrue(c[1].endswith("# ; ~") and c[2].endswith("# , ~"), f"{c[1]} / {c[2]}")
        self.assertTrue(c[3].endswith("# ! ~") and c[4].endswith("# . ~"))

    def test_a_text_without_any_punctuation_is_cut_at_word_boundaries(self):
        text = "кот сидит на тёплом окне и смотрит как по улице идут люди а собаки бегают вокруг них без конца "
        c = chunks(text * 30 + ".")
        self.assertGreaterEqual(len(c), 5)
        for chunk in c:
            self.assertLess(len(chunk.split(" ")), 251, f"{len(chunk.split(' '))} phonemes")
        self.assertTrue(all(chunk.endswith("# , ~") for chunk in c[:-1]))

    def test_prepositions_keep_their_voice_unless_a_voiceless_consonant_follows(self):
        for text, at, word, phones in [
            ("Там в облаках перед народом.", 1, "в", "v"),
            ("Идут в ногу.", 1, "в", "v"),
            ("В вазе стояли цветы.", 0, "в", "v"),
            ("В темнице.", 0, "в", "f"),
            ("В селе.", 0, "в", "f"),
            ("Вышел из дома.", 1, "из", "$ z"),
            ("Вышел из леса.", 1, "из", "$ z"),
            ("Из шкапа.", 0, "из", "I s"),
            ("Без друга.", 0, "без", "B e z"),
            ("Без окон.", 0, "без", "B e z"),
            ("Под ним.", 0, "под", "p ^ d"),
            ("Под цепью.", 0, "под", "p ^ t"),
            ("Над озером.", 0, "над", "n ^ d"),
            ("Над ковалим.", 0, "над", "n @ t"),
            ("Об этом.", 0, "об", "^ b"),
            ("Об пол.", 0, "об", "^ p"),
            # a voiceless consonant is never voiced: с Бабою, к воде, от него
            ("Там ступа с Бабою.", 2, "с", "s"),
            ("К воде.", 0, "к", "k"),
            ("От него.", 0, "от", "@ t"),
        ]:
            self.assertEqual(words(chunks(text)[0])[at], phones, f"{word} in {text!r}")

    def test_the_preposition_o_is_always_a_circumflex(self):
        self.assertEqual(said("Думал о море."), "d u m @ l | ^ | m o R $")
        self.assertEqual(said("Мы говорили о погоде."), "m I | g @ v ^ R i L $ | ^ | p ^ g o D $")

    def test_single_letter_words_are_spoken_as_clitics(self):
        # "и" right before the stress is "I", elsewhere "$"; "у" is "J"; "на" keeps its reduction
        self.assertEqual(said("Там лес и дол"), "t a m | L e s | I | d o l")
        self.assertEqual(said("Песчаный и пустой"), "P $ W A n I j | $ | p J s t o j")
        self.assertEqual(said("У моря"), "J | m ^ R A")
        self.assertEqual(said("Избушка там на курьих ножках"), "I z b u S k @ | t a m | n ^ | k u R j $ x | n o S k @ x")

    def test_english_words_are_said_with_a_russian_accent(self):
        self.assertEqual(said("Привет Hello"), "p R $ V e t | x ^ l o J")
        self.assertEqual(said("Спасибо thanks"), "s p ^ C i b @ | s E n k s")
        self.assertEqual(said("Наш server"), "n a S | C O r V $ r")  # с soft as in сервер
        self.assertEqual(said("Вставь USB"), "f s t a F | j U I z B $")  # the letter names as one word, stressed on the first
        # names Russians have their own word for
        self.assertEqual(said("iPhone и Windows"), "^ j f o n | I | V i n d @ f s")  # айфо́н, ви́ндовс

    def test_digits_and_marks_are_read_as_russian(self):
        # двадцать пять: the "и" is the reduced "I", the "а" carries the stress
        self.assertEqual(said("Мне 25 лет"), "m N e | D v a c I T | P A T | L e t")
        # две тысячи пять, три точка пять; the dash is a pause; "в" is voiced before "две"
        self.assertEqual(said("В 2025 году — 3.5 процента"),
                         "v | d V e | t y C $ Q $ | D v a c I T | P A T | g o d J | t R i | t o Q k @ | P A T | p r ^ c E n t @")
        # '+' after a vowel stresses it, whatever the files say: повтори́, молоко́
        self.assertEqual(said("Повтори+ молоко"), "p @ f t ^ R i | m @ l ^ k o")
        self.assertEqual(said("молоко+"), "m @ l ^ k o")

    def test_stress_comes_from_the_overrides_before_the_dictionary(self):
        # времени 0 in assets/stress-ru-overrides.txt; the dictionary has времени 2
        self.assertEqual(said("Времени нет"), "v R e M $ N $ | N e t")
        # a mark in the text still comes first
        self.assertEqual(said("Это сто+ит"), "E t @ | s t o $ t")
        # Apple's voice stresses больши́е and the compounds of three and four on the э
        self.assertEqual(said("Большие дома"), "b ^ L S y I | d ^ m a")
        self.assertEqual(said("Трёхэтажный дом"), "t R O x E t @ Z n I j | d o m")
        self.assertEqual(said("Четырёхэтажный дом"), "Q $ t I R O x E t @ Z n I j | d o m")
        # обе́даешь and its three: the dictionary's е is right
        self.assertEqual(said("Обедаешь"), "^ B e d @ j S")
        self.assertEqual(said("Обедайте"), "^ B e d @ j T $")
        self.assertEqual(said("Обедали"), "^ B e d @ L $")

    def test_the_words_apple_s_voice_stresses_as_the_dictionary_does_are_left_to_it(self):
        self.assertEqual(said("После обеда"), "p o s L $ | ^ B e d @")
        self.assertEqual(said("Мы обедаем"), "m I | ^ B e d @ j m")
        self.assertEqual(said("Личною"), "L $ Q n o Y")
        self.assertEqual(said("Большее"), "b o L S I I")
        self.assertEqual(said("Большей"), "b o L S I j")

    def test_pozhaluysta_keeps_a_hard_l_and_no_uy_as_apple_s_voice_says_it(self):
        self.assertEqual(said("Пожалуйста"), "p ^ Z a l s t @")
        self.assertEqual(said("Пожалуй"), "p ^ Z a l J j")

    def test_apple_reads_the_numbers_and_chtoby_like_this(self):
        self.assertEqual(said("Чтобы"), "S t o b I")
        self.assertEqual(said("Чтоб"), "S t o p")
        self.assertEqual(said("Пятьдесят"), "P I D $ C A t")
        self.assertEqual(said("пятьсот"), "P @ c o t")
        self.assertEqual(said("шестьсот"), "S I s o t")
        # потом́, not по́том
        self.assertEqual(said("Я потом приду"), "j A | p ^ t o m | p R $ d u")
        # То́кио with a full last о (the user's choice: Apple's voice reduces it to а)
        self.assertEqual(said("В Токио"), "f | t o K $ o")

    def test_the_preposition_pro_loses_its_stress_like_the_others(self):
        self.assertEqual(said("Про меня"), "p r @ | M $ N A")
        self.assertEqual(said("Про это"), "p r ^ | E t @")

    def test_the_overrides_come_before_the_yo_rule(self):
        self.assertEqual(said("Трёхэтажный"), "t R O x E t @ Z n I j")
        self.assertEqual(said("Ёбаный"), "j O b @ n I j")
        self.assertEqual(said("Ёлка"), "j O l k @")

    def test_the_е_an_llm_writes_for_ё_is_said_as_ё(self):
        for written, with_yo in [
            ("надежный", "надёжный"), ("черный", "чёрный"), ("пошел", "пошёл"), ("поет", "поёт"), ("трех", "трёх"),
            ("четвертый", "четвёртый"), ("ее", "её"), ("безнадежный", "безнадёжный"),
            ("черных", "чёрных"), ("озера", "озёра"), ("четвертую", "четвёртую"),
            ("четырехкомнатную", "четырёхкомнатную"),
        ]:
            self.assertEqual(said(written), said(with_yo), written)
        self.assertEqual(said("счет"), said("счёт"))

    def test_the_е_that_stays_is_not_said_as_ё(self):
        for kept in ["все", "всех", "осел", "вес", "сел", "ель", "села", "звезды", "моем", "мел", "лет", "смел", "плен"]:
            self.assertNotEqual(said(kept), said(kept.replace("е", "ё")), kept)
        for kept in ["поднесено", "решено", "берег", "ведро", "перед"]:
            self.assertNotEqual(said(kept), said(kept.replace("е", "ё")), kept)
        self.assertNotEqual(said("железобетонный"), said("желёзобетонный"))

    def test_the_pause_after_a_chunk_depends_on_how_it_ends(self):
        s = lambda c: pause_after(list(c))
        self.assertEqual(s(["t", "a", "m", "#", ".", "~"]), PAUSE_AFTER_SENTENCE)
        self.assertEqual(s(["t", "a", "m", "#", "!", "~"]), PAUSE_AFTER_SENTENCE)
        self.assertEqual(s(["t", "a", "m", "#", ",", "~"]), PAUSE_AFTER_CLAUSE)
        self.assertEqual(s(["t", "a", "m", "#", ";", "~"]), PAUSE_AFTER_CLAUSE)

    def test_every_phoneme_the_front_end_makes_is_in_the_voices_phone_map(self):
        m = phone_map()
        text = (assets.dir() / "texts" / "russian-with-english-words.txt").read_text(encoding="utf-8")
        for p in (p for c in chunks(text) for p in c.split(" ")):
            self.assertIn(p, m, f"phoneme {p} is not in symmap.json")
        self.assertTrue((assets.voice_dir() / ESPRESSO_WRNN_NET).is_file())


@unittest.skipUnless(RUST_PHONEMES.is_file(), "the Rust front-end (target/release/examples/phonemes) is not built")
class SamePhonemesAsTheRustEngine(unittest.TestCase):
    """The two engines are developed together: a text comes out as the same phonemes."""

    TEXTS = [REPO / "assets" / "texts" / "russian.txt", REPO / "assets" / "texts" / "russian-with-english-words.txt",
             Path(__file__).parent / "data" / "generated.txt"]

    def test_the_texts_of_the_repository(self):
        for path in self.TEXTS:
            text = path.read_text(encoding="utf-8")
            rust = rust_phonemes(text)
            self.assertEqual(rust, chunks(text), str(path))

    def test_thousands_of_word_forms_and_prepositions(self):
        words_ = [l.split("\t")[0] for l in (assets.dir() / "stress-ru.txt").read_text(encoding="utf-8").split("\n") if l]
        sample = random.Random(11).sample(words_, 1500)
        for f in ("hard-e-ru.txt", "e-to-yo-ru-overrides.txt", "stress-ru-overrides.txt"):
            for line in (assets.dir() / f).read_text(encoding="utf-8").split("\n"):
                w = line.split("#")[0].split()
                if w:
                    sample.append(w[0])
        text = ". ".join(sample) + "."
        self.assertEqual(rust_phonemes(text), chunks(text))


class Lists(unittest.TestCase):
    """The stress files and the two е lists: the Rust engine's unit tests (`stress_dict.rs`,
    `hard_e.rs`, `e_to_yo.rs`)."""

    def test_every_word_is_found_with_its_stress(self):
        text = "# comment line\n\n" + "".join(f"а{i // 100 % 10}о{i // 10 % 10}е{i % 10}\t{i % 3}\n" for i in range(1000))
        d = stress_dict.Dict.parse(text, Path("test"))
        for i in range(1000):
            w = f"а{i // 100 % 10}о{i // 10 % 10}е{i % 10}"
            self.assertEqual(d.get(w), (i % 3, False), w)

    def test_words_outside_the_dictionary_are_not_found(self):
        d = stress_dict.Dict.parse("а0о0е0\t0\n", Path("test"))
        for w in ["", "а", "а0о0е", "а0о0е0 ", "я0о0е0", "а9о9е9", "а9о9е90", "б0о0е0"]:
            self.assertIsNone(d.get(w), repr(w))

    def test_prefix_order_matches_word_order(self):
        words_ = ["а", "аб", "абв", "абвг", "абвгд"] + [f"абвг{c}" for c in "дейя"]
        text = "".join(f"{w}\t{i % 2 % sum(c in stress_dict.VOWELS for c in w)}\n" for i, w in enumerate(words_))
        d = stress_dict.Dict.parse(text, Path("test"))
        self.assertEqual(sorted(words_), words_, "the test itself must be sorted")
        for i, w in enumerate(words_):
            self.assertEqual(d.get(w), (i % 2 % sum(c in stress_dict.VOWELS for c in w), False), w)
        self.assertIsNone(d.get("аа"))
        self.assertIsNone(d.get("абвгг"))

    def test_unsorted_lines_are_sorted(self):
        d = stress_dict.Dict.parse("абвгд\t0\nаб\t0\nа\t0\nабв\t0\n", Path("test"))
        self.assertEqual([d.get(w) for w in ("а", "аб", "абв", "абвгд")], [(0, False)] * 4)
        self.assertEqual(len(d), 4)

    def test_overrides_lines_take_any_whitespace_and_a_comment_after_the_fields(self):
        d = stress_dict.Dict.parse("  стоит\t1   # the verb\n\n# обед\nОбед 0\nобеда\t0\th # noun\n".lower(), Path("o"))
        self.assertEqual(d.get("стоит"), (1, False))
        self.assertEqual(d.get("обед"), (0, False))
        self.assertEqual(d.get("обеда"), (0, True))
        self.assertIsNone(d.get("обедать"))

    def test_flags_and_bad_lines(self):
        error = lambda t: self.assertRaises(ValueError, stress_dict.Dict.parse, t, Path("t"))
        d = stress_dict.Dict.parse("а\t0\nабова\t2\th\n", Path("t"))
        self.assertEqual(d.get("а"), (0, False))
        self.assertEqual(d.get("абова"), (2, True))
        error("абв\t2\n")  # index past the vowels
        error("абв\tx\n")  # index is not a number
        error("абв\t1\tz\n")  # unknown flag
        error("абв\n")  # no index
        error("стоит один\n")

    def test_a_word_is_only_itself_and_a_stem_every_word_that_begins_with_it(self):
        positions = lambda text, word: hard_e.parse(text, Path("hard-e-ru.txt")).get(word)
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "темп"), [1])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "темпа"), [], "a word is one word form")
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "температура"), [])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "модель"), [3])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "модели"), [], "модели is another word form")
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "смоделировать"), [])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "секс"), [1])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "сексуально"), [1])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "сексолог"), [1])
        self.assertEqual(positions("тэмп\nмодэль\nсэкс-\n", "гетеросексуальный"), [], "a stem begins a word")

    def test_a_word_comes_before_a_stem_and_the_longest_stem_first(self):
        positions = lambda text, word: hard_e.parse(text, Path("t")).get(word)
        self.assertEqual(positions("тэнд-\nтэндэр-\n", "тендеры"), [1, 4])
        self.assertEqual(positions("тэнд-\nтэндэр-\n", "тенденциозный"), [1])
        self.assertEqual(positions("тэнд-\nтэндэнция\n", "тенденция"), [1, 4])
        self.assertEqual(positions("тэндэнция\nтэнд-\n", "тенденциозный"), [1])

    def test_without_any_mark_every_e_is_said_as_e(self):
        positions = lambda text, word: hard_e.parse(text, Path("t")).get(word)
        self.assertEqual(positions("модель-\n", "моделью"), [3])
        self.assertEqual(positions("детектив\n", "детектив"), [1, 3])
        self.assertEqual(positions("ТЕННИС\n", "теннис"), [1])
        self.assertEqual(positions("тэрап-\n", "терапевт"), [1])
        self.assertEqual(positions("тэрап-\n", "терапия"), [1])

    def test_an_e_of_the_entry_goes_with_a_real_e_of_the_word_and_only_an_e_is_said_as_e(self):
        positions = lambda text, word: hard_e.parse(text, Path("t")).get(word)
        self.assertEqual(positions("экспрэс-\n", "экспресс"), [5])
        self.assertEqual(positions("экспрэс-\n", "экспрессивный"), [5])
        self.assertEqual(positions("поэтэс-\n", "поэтесса"), [4])
        self.assertEqual(positions("мэр\n", "мэр"), [], "the э of мэр is what the rules read anyway")
        self.assertEqual(positions("мэр\n", "мер"), [1], "the entry is read as written for the word's е")
        self.assertEqual(positions("фуэтэ-\n", "фуэте"), [4])

    def test_what_is_not_an_entry(self):
        error = lambda t: self.assertRaises(ValueError, hard_e.parse, t, Path("t"))
        error("модэль модэль\n")
        error("-\n")
        error("мо-дел\n")
        error("model\n")
        error("ирис\n")
        error("аоия\n")
        hard_e.parse("модэль-\n\n\n", Path("t"))

    def test_a_word_written_with_ё_is_forced_and_with_е_kept(self):
        lst = e_to_yo.parse("счёт\nвсе\n", Path("t"))
        self.assertEqual(lst.word("счет"), ("счёт",))
        self.assertEqual(lst.word("все"), (None,))
        self.assertIsNone(lst.word("осел"), "the list does not have the word")
        self.assertIsNone(lst.word("счёт"), "a word with ё is what fix is not called for")

    def test_a_stem_covers_every_word_that_begins_with_it_the_longest_first(self):
        lst = e_to_yo.parse("трёх-\nчетырёх-\n", Path("t"))
        self.assertEqual(lst.stem("трехкомнатный"), ("трех", "трёх"))
        self.assertEqual(lst.stem("трех"), ("трех", "трёх"), "a stem catches even the bare word")
        self.assertEqual(lst.stem("четырехкомнатный"), ("четырех", "четырёх"))
        self.assertIsNone(lst.stem("смоделированный"), "a stem begins a word, it is not looked for inside one")
        lst = e_to_yo.parse("трёх-\nтрёхк-\n", Path("t"))
        self.assertEqual(lst.stem("трехкомнатный")[1], "трёхк")
        self.assertEqual(lst.stem("трехтомный")[1], "трёх")

    def test_comments_capitals_and_whitespace_are_fine(self):
        lst = e_to_yo.parse("# head\n\n  ВСЁ-   # всё\n\n\tЧЕТВЁРТУЮ\t# said with its ё\n", Path("t"))
        self.assertEqual(lst.entries, 2)
        self.assertEqual(lst.stem("всеединство"), ("все", "всё"))
        self.assertEqual(lst.word("четвертую"), ("четвёртую",))
        d = hard_e.parse("# head\n\n  Модэл-   # моде́ль\n\tТЕСТ\t# тэст\n", Path("t"))
        self.assertEqual(d.entries, 2)
        self.assertEqual(d.get("модель"), [3])
        self.assertEqual(d.get("тест"), [1])

    def test_what_is_not_an_e_to_yo_entry(self):
        error = lambda t: self.assertRaises(ValueError, e_to_yo.parse, t, Path("t"))
        error("всё всё\n")
        error("-\n")
        error("всё-и\n")
        error("snow\n")
        error("веда-\n")
        error("мир\n")
        e_to_yo.parse("всё-\n\n\n", Path("t"))


if __name__ == "__main__":
    unittest.main()
