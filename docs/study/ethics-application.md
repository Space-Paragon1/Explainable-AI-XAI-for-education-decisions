# Ethics application: a draft

Answers to what most ethics boards ask about [the study](protocol.md). Forms differ: copy what fits yours
and replace everything in [square brackets]. **Nothing here has been submitted or approved.** Do not recruit
anyone, not even for the pilot, before you have the board's decision in writing.

## Decide first

These are yours to settle; the board will ask.

| Question | Why it matters |
|---|---|
| Who is responsible, and at which institution? | Without an institution there is usually no board. A supervisor or partner there can apply |
| Where do participants come from? | Your own colleagues may feel obliged to take part |
| What are they paid? | [About 30 minutes each: 24 cases and a questionnaire.] Fair pay, also for those who stop |
| Where are answers stored, and until when? | Data protection law, above all in the EU and the UK |
| All five conditions, or three? | 750 or 450 people to find 10 points in every comparison, see the protocol |

## Summary in plain words

Software that predicts which students may need support often shows reasons for its predictions. Reasons
might help advisors notice when the software is wrong, or make them trust it when they should not. We ask
academic advisors to judge 24 invented students, first alone and then with the software's prediction and
one of five kinds of explanation, chosen at random. We measure how often they follow right and wrong
predictions. The result says which explanations are safe to show.

## Participants

- **Who:** adults who work as academic advisors or tutors. Nobody under 18, no patients, no prisoners.
- **How many:** [750 or 450], and five for a pilot. The protocol shows how the number was worked out.
- **Recruitment:** [professional associations, a panel provider]. Not by a person's own manager.
- **Left out:** people who helped to build the software.

## What they do

Read the information sheet and agree; answer three questions about their work; judge 24 cases; fill in a
short questionnaire; read the debriefing. It is done online, once, in about [30] minutes.

## Risks and what is done about them

| Risk | Answer |
|---|---|
| Boredom, time | 30 minutes, breaks at any point, stop at any time with full pay |
| Feeling tested | The sheet says that the software is tested, not the person. No individual results, except on request |
| Taking away false trust or mistrust in such software | The debriefing says how often the software was wrong, and in which cases |
| Being recognised | No names, addresses or IP addresses stored; groups under ten are not reported |
| An employer learns about answers | Employers are told nothing, not even who took part |

**Deception.** Participants are told before they start that the students are invented and that the software
makes mistakes. How often is told afterwards, because knowing it would change the behaviour being studied.
Some boards call this incomplete disclosure and want it named.

**Benefits.** None for the person apart from the pay. For students: explanations that do not mislead those
who decide about their support.

## Data

- **Collected:** decisions, confidence, times, questionnaire answers, years of experience (in three groups),
  kind of work and of institution.
- **Not collected:** names, e-mail addresses, IP addresses. The answers are kept under a random code. The study
  software writes no list of visitors; [check that the server in front of it does not either]. Pay is handled by [the panel provider], who does
  not see the answers.
- **Kept:** on [an encrypted server of the institution] until [date].
- **Published:** the answers without anything that could identify a person, with the analysis code. The
  consent sheet says so. After that they cannot be taken back.
- **No real student's data** is used at any point.

## Information sheet and consent

The first page of the study shows these words. The names, the pay and the contacts come from `texts.json`. If
the board asks for changes, change the page (`web/src/study/Welcome.tsx`) as well.

> **Do explanations help advisors decide?**
>
> You are invited to a study by [name, institution]. Please read this before you decide.
>
> **What you do.** You judge 24 invented students: should they be offered support? You decide first on your
> own, then after seeing what a prediction software says. Some people also see an explanation. Three pages
> only check that the questions are read. It takes about [30] minutes.
>
> **The software makes mistakes.** We will tell you how many at the end.
>
> **Your data.** We store your answers, how long you took, and three facts about your work. We do not ask for or
> store your name or address. We publish the answers so that others can check our results. Nobody can tell from them who you are.
>
> **Your choice.** You can stop at any time. You are paid [amount] even then. Because we do
> not store your name, we cannot find your answers to delete them once you have finished.
>
> **Questions:** [name, contact]. **Complaints:** [ethics office, contact, reference number].
>
> ☐ I am 18 or older, I have read this, and I agree to take part.

## Debriefing

> Thank you. The software was right about 16 of the 24 students and wrong about 8. Here is what was true of
> each one, and what you decided. [table]
>
> We wanted to know whether explanations help people notice such mistakes, or make them easier to miss. You
> saw [condition]. If anything about the study bothered you, please tell us: [contact].

## To attach

- [ ] [The protocol](protocol.md), and the registration once it exists
- [ ] The information sheet, consent and debriefing, in every language used
- [ ] The questionnaire, and pictures of one case in each condition
- [ ] Permission from [the organisation] through which you recruit
- [ ] [A data protection assessment], if your institution asks for one
