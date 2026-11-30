# Characters

A character that appears in more than one project lives here, not inside a project. A project's story names the
character by id and takes the look from this folder, so the same person walks into every video.

```
shared/characters/<id>/
  character.json   who she is, the locked description, the open choices, and the gallery list
  refs/            the pictures the description was taken from
  gallery/         pictures made while deciding the look, and index.html built from character.json
```

`character.json`:

```json
{
  "id": "sev1", "name": "SEV-1", "status": "draft",
  "origin": "where the character comes from and what is owed to whom",
  "locked": {"face": "…", "hair": "…", "eyes": "…", "pin": "…", "age": "…"},
  "open": ["what is still being decided"],
  "never": ["what must not appear"],
  "gallery": [{"file": "pin_triangle.png", "group": "Hair pins", "title": "Warning triangle", "note": "…"}]
}
```

- **`status`** is `draft` until the owner locks the look, then `locked`. A project's storyboard uses a character
  only once it is locked.
- **`locked`** holds the exact wording that goes into every picture prompt. It is written once and pasted, never
  retyped: the video model's start frames are made from text alone, so the words are what keeps her the same.
- **The folder of a character is not in the public repository** (`.gitignore`); this file and the convention are.

Build and view the gallery on a phone:

```bash
.venv/bin/python tools/character_gallery.py shared/characters/<id>
.venv/bin/python tools/phone_page.py shared/characters/<id>/gallery --ttl 7200
```
