# 13. Speakers aged 20 or older, CC BY 4.0, and the maintainer as data controller

- Status: Accepted
- Date: 2026-12-08

## Context

Recording for the evaluation set (Phase 2) cannot start until three
questions in the consent form template are answered: the minimum age of a
speaker, the license of the published recordings, and who is the data
controller under Thailand's Personal Data Protection Act B.E. 2562 (PDPA).

- Under the Civil and Commercial Code a person becomes an adult at 20. The
  PDPA asks for the consent of a minor's guardian in most cases, so the
  policy's earlier "18 or older" needed either guardian consent for
  speakers aged 18 and 19 or a higher minimum age.
- The dataset is meant to be used for research and by products that
  recognise Thai-English speech, including commercial ones.
- The project is a personal repository, not run by a company or a
  university.

## Decision

- **Minimum age 20.** Only speakers aged 20 or older are recorded. The
  consent form asks the speaker to confirm it, and the youngest age range in
  the speaker metadata becomes `20-24`.
- **CC BY 4.0** for the published audio and transcripts. The consent form
  says plainly that anyone may use the recordings, commercially too.
- **The maintainer, as an individual, is the data controller.** Their name
  and contact details are written into each printed consent form and into
  the dataset card when the dataset is released. They are not committed to
  this repository.

## Alternatives considered

- **18 or older with guardian consent for 18 and 19.** More possible
  speakers, but a second consent path for a small age band, with more room
  for mistakes.
- **CC BY-NC 4.0.** Protects speakers from commercial use, but rules out the
  products the dataset is meant to help, and makes the license of any model
  trained on it unclear.
- **CC BY-SA 4.0.** Allows commercial use, but the share-alike clause is
  hard to apply to models trained on the data.
- **A university or company as controller.** Would need an ethics or legal
  process that the project does not have.

## Consequences

- No guardian consent path is needed; recruitment must check the age.
- Speaker metadata written with the old `18-24` range no longer validates.
  No recording had been made, so no data changes.
- Models trained on the dataset can carry permissive licenses, subject to
  the base model's license.
- Two things are still open before the first recording: the retention
  period of private raw recordings, and a review of the consent form by
  someone qualified in Thai data protection law.
