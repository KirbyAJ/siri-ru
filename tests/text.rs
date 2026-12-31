//! The front-end: how text becomes the phonemes of the voice.  No model is run, so this
//! is fast; `--frames` prints the same phonemes.

use siri_ru::voice::{load_phone_map, pause_after, PAUSE_AFTER_CLAUSE, PAUSE_AFTER_SENTENCE, ESPRESSO_WRNN_NET};
use siri_ru::{assets, g2p_ru};
use std::collections::HashMap;

fn phone_map() -> HashMap<String, i32> {
    load_phone_map(&assets::voice_dir().expect("assets/voice")).expect("symmap.json")
}

/// The phoneme chunks of a text, each one string.
fn chunks(text: &str) -> Vec<String> {
    g2p_ru::text_to_chunks(text, &phone_map()).iter().map(|c| c.join(" ")).collect()
}

/// The words of one chunk: the phonemes between the `#`, punctuation left out.
fn words(chunk: &str) -> Vec<String> {
    let (mut out, mut word) = (Vec::new(), Vec::new());
    for p in chunk.split(' ') {
        match p {
            "#" => {
                if !word.is_empty() {
                    out.push(word.join(" "));
                }
                word.clear();
            }
            "," | "." | ":" | ";" | "!" | "?" | "~" => {}
            _ => word.push(p.to_string()),
        }
    }
    if !word.is_empty() {
        out.push(word.join(" "));
    }
    out
}

/// The words of a short text, as a string a test can compare with.
fn said(text: &str) -> String {
    chunks(text).iter().flat_map(|c| words(c)).collect::<Vec<_>>().join(" | ")
}

#[test]
fn a_line_break_is_a_word_boundary() {
    assert_eq!(chunks("И днём и ночью кот учёный\nВсё ходит по цепи кругом.").len(), 1);
    assert_eq!(
        chunks("И днём и ночью кот учёный\nВсё ходит по цепи кругом."),
        chunks("И днём и ночью кот учёный Всё ходит по цепи кругом.")
    );
}

#[test]
fn a_sentence_ends_at_a_full_stop_a_question_or_an_exclamation_mark_only() {
    assert_eq!(chunks("Первое предложение. Второе").len(), 2);
    assert_eq!(chunks("Вопрос? Да! Нет.").len(), 3);
    assert_eq!(chunks("Там чудеса: там леший бродит, русалка сидит; всё так.").len(), 1);
    assert!(chunks("Первое предложение. Второе")[0].ends_with("# . ~"));
    assert!(chunks("Вопрос? Да")[0].ends_with("# ? ~"));
}

#[test]
fn an_ellipsis_is_one_clause_mark() {
    assert_eq!(chunks("Там русский дух... там Русью пахнет!").len(), 1);
    assert!(chunks("Там русский дух... там")[0].contains("x # , # t a m"), "the `...` is a comma");
}

#[test]
fn a_sentence_too_long_for_the_model_is_cut_at_its_last_clause_mark() {
    let text = std::fs::read_to_string(assets::dir().unwrap().join("texts/russian.txt")).unwrap();
    let chunks = chunks(&text);
    assert_eq!(chunks.len(), 5, "three sentences, the long middle one cut in three");
    for c in &chunks {
        assert!(c.split(' ').count() < 251, "a chunk has to stay inside the model's 251 phonemes: {}", c);
    }
    assert!(chunks[0].ends_with("# . ~"), "{}", chunks[0]);
    // the cuts fall on clause marks (после «полны;» и «леса,»), so the pieces end like clauses do
    assert!(chunks[1].ends_with("# ; ~") && chunks[2].ends_with("# , ~"), "{} / {}", chunks[1], chunks[2]);
    assert!(chunks[3].ends_with("# ! ~") && chunks[4].ends_with("# . ~"));
}

#[test]
fn a_text_without_any_punctuation_is_cut_at_word_boundaries() {
    let text = "кот сидит на тёплом окне и смотрит как по улице идут люди а собаки бегают вокруг них без конца ";
    let chunks = chunks(&format!("{}.", text.repeat(30)));
    assert!(chunks.len() >= 5);
    for c in &chunks {
        assert!(c.split(' ').count() < 251, "{} phonemes", c.split(' ').count());
    }
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.ends_with("# , ~")));
}

#[test]
fn prepositions_keep_their_voice_unless_a_voiceless_consonant_follows() {
    for (text, at, word, phones) in [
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
        // a voiceless consonant is never voiced: с Бабою, к воде, от него
        ("Там ступа с Бабою.", 2, "с", "s"),
        ("К воде.", 0, "к", "k"),
        ("От него.", 0, "от", "@ t"),
    ] {
        assert_eq!(words(&chunks(text)[0])[at], phones, "{} in {:?}", word, text);
    }
}

#[test]
fn the_preposition_o_is_always_a_circumflex() {
    assert_eq!(said("Думал о море."), "d u m @ l | ^ | m o R $");
    assert_eq!(said("Мы говорили о погоде."), "m I | g @ v ^ R i L $ | ^ | p ^ g o D $");
}

#[test]
fn single_letter_words_are_spoken_as_clitics() {
    // "и" right before the stress is "I", elsewhere "$"; "у" is "J"; "на" keeps its reduction
    assert_eq!(said("Там лес и дол"), "t a m | L e s | I | d o l");
    assert_eq!(said("Песчаный и пустой"), "P $ W A n I j | $ | p J s t o j");
    assert_eq!(said("У моря"), "J | m ^ R A");
    assert_eq!(said("Избушка там на курьих ножках"), "I z b u S k @ | t a m | n ^ | k u R j $ x | n o S k @ x");
}

#[test]
fn english_words_are_said_with_a_russian_accent() {
    assert_eq!(said("Привет Hello"), "p R $ V e t | x ^ l o J");
    assert_eq!(said("Спасибо thanks"), "s p ^ C i b @ | s E n k s");
    assert_eq!(said("Наш server"), "n a S | C O r V $ r"); // с soft as in сервер
    assert_eq!(said("Вставь USB"), "f s t a F | j U I z B $"); // the letter names as one word, stressed on the first
    // names Russians have their own word for
    assert_eq!(said("iPhone и Windows"), "^ j f o n | I | V i n d @ f s"); // айфо́н, ви́ндовс
}

#[test]
fn digits_and_marks_are_read_as_russian() {
    // двадцать пять: the "и" is the reduced "I", the "а" carries the stress
    assert_eq!(said("Мне 25 лет"), "m N e | D v a c I T | P A T | L e t");
    // две тысячи пять, три точка пять; the dash is a pause; "в" is voiced before "две"
    assert_eq!(
        said("В 2025 году — 3.5 процента"),
        "v | d V e | t y C $ Q $ | D v a c I T | P A T | g o d J | t R i | t o Q k @ | P A T | p r ^ c E n t @"
    );
    // '+' after a vowel stresses it, whatever the files say: повтори́, молоко́
    assert_eq!(said("Повтори+ молоко"), "p @ f t ^ R i | m @ l ^ k o");
    assert_eq!(said("молоко+"), "m @ l ^ k o");
}

#[test]
fn stress_comes_from_the_overrides_before_the_dictionary() {
    // времени 0 in assets/stress-ru-overrides.txt; the dictionary has времени 2
    assert_eq!(said("Времени нет"), "v R e M $ N $ | N e t");
    // a mark in the text still comes first
    assert_eq!(said("Это сто+ит"), "E t @ | s t o $ t");
    // Apple's voice stresses больши́е and the compounds of three and four on the э, where the
    // dictionary says otherwise (tools/apple_says_stress.py has the measurements)
    assert_eq!(said("Большие дома"), "b ^ L S y I | d ^ m a");
    assert_eq!(said("Трёхэтажный дом"), "t R O x E t @ Z n I j | d o m");
    assert_eq!(said("Четырёхэтажный дом"), "Q $ t I R O x E t @ Z n I j | d o m");
    // обе́даешь and its three: the dictionary's е is right.  Apple's voice says обеда́ешь
    // there and is not followed; they have no line in the overrides on purpose
    assert_eq!(said("Обедаешь"), "^ B e d @ j S");
    assert_eq!(said("Обедайте"), "^ B e d @ j T $");
    assert_eq!(said("Обедали"), "^ B e d @ L $");
}

#[test]
fn the_words_apple_s_voice_stresses_as_the_dictionary_does_are_left_to_it() {
    // обе́д and обе́дать, лично́ю, бо́льшее and бо́льшей: Apple's voice says them as the dictionary
    // does, and the overrides used to say о́бед, ли́чною, больше́е (tools/apple_says_stress.py)
    assert_eq!(said("После обеда"), "p o s L $ | ^ B e d @");
    assert_eq!(said("Мы обедаем"), "m I | ^ B e d @ j m");
    assert_eq!(said("Личною"), "L $ Q n o Y");
    assert_eq!(said("Большее"), "b o L S I I");
    assert_eq!(said("Большей"), "b o L S I j");
}

#[test]
fn pozhaluysta_keeps_a_hard_l_and_no_uy_as_apple_s_voice_says_it() {
    // пажа́лста: the уй is not pronounced and the л stays hard - Apple's recording is 7 units
    // nearer the hard л than to the soft one the irregular table had.  пожалуй has its у, and
    // matches the voice frame for frame
    assert_eq!(said("Пожалуйста"), "p ^ Z a l s t @");
    assert_eq!(said("Пожалуй"), "p ^ Z a l J j");
}

#[test]
fn apple_reads_the_numbers_and_chtoby_like_this() {
    // measured against Apple's own audio: што́бы, пятьдеСЯТ with an и in the first
    // syllable, пятьсо́т, шестьсо́т
    assert_eq!(said("Чтобы"), "S t o b I");
    assert_eq!(said("Чтоб"), "S t o p");
    assert_eq!(said("Пятьдесят"), "P I D $ C A t");
    assert_eq!(said("пятьсот"), "P @ c o t");
    assert_eq!(said("шестьсот"), "S I s o t");
    // потом́, not по́том
    assert_eq!(said("Я потом приду"), "j A | p ^ t o m | p R $ d u");
    // То́кио with a full last о (the user's choice: Apple's voice reduces it to а)
    assert_eq!(said("В Токио"), "f | t o K $ o");
}

#[test]
fn the_preposition_pro_loses_its_stress_like_the_others() {
    // measured against Apple's audio: пра меня, as на, по, за and the rest
    assert_eq!(said("Про меня"), "p r @ | M $ N A");
    assert_eq!(said("Про это"), "p r ^ | E t @");
}

#[test]
fn the_overrides_come_before_the_yo_rule() {
    // трёхэтажный is in stress-ru-overrides.txt with the stress Apple's voice gives it (on the
    // э), so its ё is not stressed
    assert_eq!(said("Трёхэтажный"), "t R O x E t @ Z n I j");
    // everywhere else ё carries the stress, whatever the files say
    assert_eq!(said("Ёбаный"), "j O b @ n I j");
    assert_eq!(said("Ёлка"), "j O l k @");
}

#[test]
fn the_е_an_llm_writes_for_ё_is_said_as_ё() {
    // written with е, said with the ё the stress dictionary has for the word; spelled with
    // ё, said the same.  The words whose е-form the dictionary stresses wrongly (черных,
    // озера) are said with their ё by e-to-yo-ru-overrides.txt, as is четвертую
    for (written, with_ё) in [
        ("надежный", "надёжный"),
        ("черный", "чёрный"),
        ("пошел", "пошёл"),
        ("поет", "поёт"),
        ("трех", "трёх"),
        ("четвертый", "четвёртый"),
        ("ее", "её"),
        ("безнадежный", "безнадёжный"),
        ("черных", "чёрных"),
        ("озера", "озёра"),
        ("четвертую", "четвёртую"),
        // forms the dictionary has neither spelling of: the stems of the list say with ё
        ("четырехкомнатную", "четырёхкомнатную"),
    ] {
        assert_eq!(said(written), said(with_ё), "{}", written);
    }
    // счет is said from the irregulars through the corrected spelling
    assert_eq!(said("счет"), said("счёт"));
}

#[test]
fn the_е_that_stays_is_not_said_as_ё() {
    // a word whose readings differ only in ё (все - всё, осел - осёл, вес - вёз, сел - сёл)
    for kept in ["все", "всех", "осел", "вес", "сел", "ель", "села", "звезды", "моем", "мел", "лет", "смел", "плен"] {
        assert_ne!(said(kept), said(&kept.replace('е', "ё")), "{}", kept);
    }
    // the е that is unstressed in its own reading (поднесено, решено) and the word whose
    // readings differ in stress besides (берег - берёг, ведро - вёдро) stays as written
    for kept in ["поднесено", "решено", "берег", "ведро", "перед"] {
        assert_ne!(said(kept), said(&kept.replace('е', "ё")), "{}", kept);
    }
    // two е that could be ё: neither is taken (железобетонный is said with its е)
    assert_ne!(said("железобетонный"), said("желёзобетонный"));
}

#[test]
fn the_pause_after_a_chunk_depends_on_how_it_ends() {
    let s = |c: &[&str]| pause_after(&c.iter().map(|p| p.to_string()).collect::<Vec<_>>());
    assert_eq!(s(&["t", "a", "m", "#", ".", "~"]), PAUSE_AFTER_SENTENCE);
    assert_eq!(s(&["t", "a", "m", "#", "!", "~"]), PAUSE_AFTER_SENTENCE);
    assert_eq!(s(&["t", "a", "m", "#", ",", "~"]), PAUSE_AFTER_CLAUSE);
    assert_eq!(s(&["t", "a", "m", "#", ";", "~"]), PAUSE_AFTER_CLAUSE);
}

#[test]
fn every_phoneme_the_front_end_makes_is_in_the_voices_phone_map() {
    let map = phone_map();
    let text = std::fs::read_to_string(assets::dir().unwrap().join("texts/russian-with-english-words.txt")).unwrap();
    for p in chunks(&text).iter().flat_map(|c| c.split(' ')) {
        assert!(map.contains_key(p), "phoneme {} is not in symmap.json", p);
    }
    assert!(assets::voice_dir().unwrap().join(ESPRESSO_WRNN_NET).is_file());
}
