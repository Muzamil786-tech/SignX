let lastWord = "";

setInterval(() => {

    fetch("/text")
        .then(res => res.text())
        .then(data => {

            document.getElementById("output").innerText = data;

            if(data !== "" && data !== lastWord){

                fetch("/speak");

                lastWord = data;
            }

        });

}, 900);