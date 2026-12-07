# Consent form template / แบบฟอร์มขอความยินยอม (แม่แบบ)

> **Template, not legal advice.** Fill in every `[PLACEHOLDER]`, then have
> the form reviewed by someone qualified in Thai data protection law before
> the first recording. It follows [data-collection.md](../data-collection.md)
> and Thailand's Personal Data Protection Act B.E. 2562 (2019) (PDPA). Give
> the speaker a copy, and keep the signed original privately, linked only to
> the speaker's random ID. Never put it in the dataset or in git.
>
> **Decided** ([ADR 0013](../adr/0013-adult-speakers-cc-by-and-the-maintainer-as-data-controller.md)):
> speakers are 20 or older, recordings are published under CC BY 4.0, and
> the project maintainer, as an individual, is the data controller.
>
> **Still to fill in before use:** the controller's name and contact
> details (on the printed form only, never in git), the retention period of
> the private raw recordings, and the form version.

---

## Project / โครงการ

**English:** thai-codeswitch-asr is a research project that builds a public
collection of Thai speech mixed with English words, to measure and improve
speech recognition for the way people speak at work.

**ภาษาไทย:** thai-codeswitch-asr เป็นโครงการวิจัยที่จัดทำชุดข้อมูลเสียงพูด
ภาษาไทยที่มีคำภาษาอังกฤษปนอยู่ เพื่อเผยแพร่เป็นสาธารณะ
และใช้วัดผลและพัฒนาระบบรู้จำเสียงพูดให้เข้าใจการพูดในที่ทำงานจริง

| | |
|---|---|
| Data controller / ผู้ควบคุมข้อมูลส่วนบุคคล | `[NAME]`, project maintainer, as an individual / ผู้ดูแลโครงการ ในนามบุคคล |
| Contact / ช่องทางติดต่อ | `[EMAIL]` |
| Speaker ID / รหัสผู้พูด | `[spk_xxxx]` (random / สุ่ม) |

## What we collect / ข้อมูลที่เก็บ

**English:**

1. Recordings of your voice reading prompt sentences, and, if you agree
   below, short answers in your own words.
2. Transcripts of those recordings.
3. Optional details you choose to give: age range, gender (as you describe
   it), region or accent, and the recording device and environment.

We do **not** collect your name, phone number, address or ID number in the
dataset. You are identified only by the random speaker ID above.

**ภาษาไทย:**

1. เสียงของท่านขณะอ่านประโยคที่กำหนด และหากท่านยินยอมในข้อด้านล่าง
   รวมถึงคำตอบสั้น ๆ ที่ท่านพูดด้วยคำพูดของท่านเอง
2. ข้อความถอดเสียงจากการบันทึกนั้น
3. ข้อมูลเพิ่มเติมที่ท่านเลือกให้ได้ตามความสมัครใจ ได้แก่ ช่วงอายุ
   เพศ (ตามที่ท่านระบุเอง) ภูมิภาคหรือสำเนียง
   และอุปกรณ์และสภาพแวดล้อมที่ใช้บันทึกเสียง

ชุดข้อมูลจะ **ไม่** เก็บชื่อ เบอร์โทรศัพท์ ที่อยู่ หรือเลขประจำตัวของท่าน
ท่านจะถูกระบุด้วยรหัสผู้พูดแบบสุ่มด้านบนเท่านั้น

## Purpose / วัตถุประสงค์

**English:** to build, publish and use an open dataset for testing and
training speech recognition models for Thai-English speech, and to publish
research results based on it.

**ภาษาไทย:** เพื่อจัดทำ เผยแพร่ และใช้ชุดข้อมูลแบบเปิด
สำหรับทดสอบและฝึกโมเดลรู้จำเสียงพูดภาษาไทยที่มีภาษาอังกฤษปน
และเพื่อเผยแพร่ผลการวิจัยที่ใช้ชุดข้อมูลนี้

## Publication / การเผยแพร่

**English:**

- After a review that removes any personal information, your recordings and
  their transcripts will be **published openly on the internet** under the
  Creative Commons Attribution 4.0 (CC BY 4.0) license. Anyone, anywhere,
  may download, copy and use them, including for commercial purposes, as
  that license allows.
- The data is stored on the Hugging Face Hub, whose servers may be outside
  Thailand. Until the review is finished, the recordings stay in a private
  repository that only the project team can access.
- Raw recordings that are not published are kept for `[RETENTION PERIOD]`
  and then deleted.

**ภาษาไทย:**

- หลังจากตรวจสอบและลบข้อมูลส่วนบุคคลออกแล้ว เสียงและข้อความถอดเสียงของท่าน
  จะถูก **เผยแพร่เป็นสาธารณะทางอินเทอร์เน็ต** ภายใต้สัญญาอนุญาต
  ครีเอทีฟคอมมอนส์แบบแสดงที่มา 4.0 (CC BY 4.0) บุคคลใดก็ตามสามารถดาวน์โหลด
  คัดลอก และนำไปใช้ได้ รวมถึงเพื่อการค้า ตามที่สัญญาอนุญาตกำหนด
- ข้อมูลจัดเก็บบน Hugging Face Hub ซึ่งเครื่องแม่ข่ายอาจตั้งอยู่นอกประเทศไทย
  ระหว่างการตรวจสอบ ข้อมูลเสียงจะอยู่ในพื้นที่ส่วนตัว
  ที่เข้าถึงได้เฉพาะทีมงานโครงการเท่านั้น
- ไฟล์เสียงต้นฉบับที่ไม่ได้เผยแพร่จะถูกเก็บไว้เป็นเวลา `[ระยะเวลาการเก็บ]`
  แล้วจึงลบทิ้ง

## Your rights / สิทธิของท่าน

**English:** Taking part is voluntary, and you can say no without giving a
reason. Under the PDPA you may ask to access, receive a copy of, correct,
delete, or restrict the use of your data, object to its use, and withdraw
your consent at any time, as easily as you gave it, by contacting
`[EMAIL]` with your speaker ID. Your recordings are then removed from the
next dataset version, and the dataset card records the change. Copies that
others downloaded from earlier versions cannot be recalled. You may also
complain to the Personal Data Protection Committee (PDPC).

**ภาษาไทย:** การเข้าร่วมเป็นไปโดยสมัครใจ ท่านสามารถปฏิเสธได้โดยไม่ต้องให้เหตุผล
ตามพระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562 ท่านมีสิทธิขอเข้าถึง
ขอรับสำเนา ขอแก้ไข ขอลบ หรือขอระงับการใช้ข้อมูลของท่าน คัดค้านการใช้ข้อมูล
และถอนความยินยอมได้ทุกเมื่อด้วยวิธีที่ง่ายเช่นเดียวกับการให้ความยินยอม
โดยติดต่อ `[EMAIL]` พร้อมแจ้งรหัสผู้พูดของท่าน
เสียงของท่านจะถูกนำออกจากชุดข้อมูลในเวอร์ชันถัดไป
และจะบันทึกการเปลี่ยนแปลงไว้ในเอกสารประกอบชุดข้อมูล
ทั้งนี้ ไม่สามารถเรียกคืนสำเนาที่ผู้อื่นดาวน์โหลดไปจากเวอร์ชันก่อนหน้าได้
ท่านยังมีสิทธิร้องเรียนต่อคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล

## Consent / การให้ความยินยอม

Tick each box you agree to. / โปรดทำเครื่องหมายในช่องที่ท่านยินยอม

- [ ] I am at least 20 years old. /
      ข้าพเจ้ามีอายุ 20 ปีบริบูรณ์ขึ้นไป
- [ ] I have read and understood this form, and my questions have been
      answered. / ข้าพเจ้าได้อ่านและเข้าใจเอกสารนี้แล้ว
      และได้รับคำตอบสำหรับข้อสงสัยครบถ้วน
- [ ] I agree to the recording of my voice reading prompt sentences, and to
      its open publication as described above. /
      ข้าพเจ้ายินยอมให้บันทึกเสียงขณะอ่านประโยคที่กำหนด
      และให้เผยแพร่เป็นสาธารณะตามที่ระบุข้างต้น
- [ ] *(Optional)* I agree to the recording and publication of short answers
      in my own words, after review. /
      *(ไม่บังคับ)* ข้าพเจ้ายินยอมให้บันทึกและเผยแพร่คำตอบสั้น ๆ
      ที่พูดด้วยคำพูดของข้าพเจ้าเอง หลังผ่านการตรวจสอบ
- [ ] I agree that my data may be stored on servers outside Thailand. /
      ข้าพเจ้ายินยอมให้จัดเก็บข้อมูลบนเครื่องแม่ข่ายนอกประเทศไทย

| | |
|---|---|
| Signature / ลายมือชื่อ | |
| Name (kept privately, not in the dataset) / ชื่อ (เก็บเป็นความลับ ไม่อยู่ในชุดข้อมูล) | |
| Date / วันที่ | |
| Collected by / ผู้เก็บข้อมูล | |
| Form version / ฉบับของแบบฟอร์ม | `[VERSION]` |
